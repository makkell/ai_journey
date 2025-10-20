import os
import polars as pl
import json
import re

from sentence_transformers import SentenceTransformer   
from dotenv import load_dotenv
from gigachat import GigaChat
from .reranker import Reranker
from .prompts import CLASSIFIER_PROMPT
from typing import Iterable, List, Dict, Any, Tuple

load_dotenv()
api_key = os.getenv("GIGACHAT_API_KEY")

CLASS_DICT = {
    "Свежие": 0.1,  # 20% Последние в жизни пользователя: 0.2 - 20% идет актуальных фактов (за проследнее время) 
    "Профильный": 0.5,  #40% идет на профильные факты (интересы, цели, хобби)
    "Актуальный": 0.2, #20%  факты за все время которые лучше всего характеризуют пользователя
    "Цикличный": 0.1, #10%  факты которые повторяются (регулярные платежи, подписки, тренировки и т.п.)
    "Бытовой": 0.1 , #10%  нейтральные, обыденные факты (поход в магазин, уборка и т.п.)
}

def get_df_from_rank(user_id: int) -> pl.DataFrame:
    history_df = pl.read_parquet('baseline/submission/data/user_history.parquet')
    facts_df = pl.read_parquet('baseline/submission/data/facts_db.parquet')
    model_embbending = SentenceTransformer('ai-forever/FRIDA')
    rank = Reranker(encoder_model=model_embbending, history_df=history_df, facts_df=facts_df)
    
    df = rank._get_context_table(user_id=user_id)
    return df

def chunked(items: List[Any], size: int) -> Iterable[List[Any]]:
    """Разбивает список на чанки фиксированного размера."""
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _facts_to_rows(user_id: int) -> List[str]:
    df_facts = get_df_from_rank(user_id=user_id)
    facts = df_facts.select(['id', 'content', 'date', 'duration', 'days_left']).to_dicts()

    out_lines = []
    for rec in facts:
        rid = rec['id']                # <-- берем id из записи
        content = rec['content']
        date = rec['date']
        duration = rec['duration']
        days_left = rec['days_left']
        out_lines.append(
            f"ид факта: {rid}\n"
            f"Факт: {content}\n"
            f"Дата: {date}\n"
            f"Длительность (в месяцах): {duration}\n"
            f"Количество дней до истечения: {days_left}\n"
            f"---"
        )
    return out_lines

def _build_payload(chunk: List[str]) -> str:
    """"Промпт + текст батча"""
    return (
        CLASSIFIER_PROMPT
        + "\nФАКТЫ (каждый факт разделён строкой '---'):\n"
        + "\n".join(chunk)
    )

def _extract_json_array(raw_text: str) -> List[Dict[str, Any]]:
    """
    1) Пытаемся распарсить целиком как JSON.
    2) Если вокруг лишние слова — вырезаем первый [...] и парсим.
    """
    try:
        obj = json.loads(raw_text)
        return obj if isinstance(obj, list) else []
    except Exception:
        pass

    m = re.search(r"\[\s*{.*}\s*\]", raw_text, flags=re.DOTALL)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, list) else []
    except Exception:
        return []

def _labels_df_from_parsed(parsed: List[Dict[str, Any]]) -> pl.DataFrame:
    """
    Преобразует массив объектов от LLM в DataFrame.
    УСТОЙЧИВА к отсутствующим полям: добавляет их как None.
    Игнорирует элементы без 'id'.
    """
    # 0) Пусто? — вернём корректную схему
    expected = {
        "id": pl.Utf8,
        "is_cyclic": pl.Boolean,
        "theme": pl.Utf8,
        "priority_score": pl.Float64,
        "confidence": pl.Float64,
        "class": pl.Utf8,
    }
    if not parsed:
        return pl.DataFrame(schema=expected)

    # 1) Оставим только объекты-словари с id
    rows = [r for r in parsed if isinstance(r, dict) and r.get("id") is not None]
    if not rows:
        return pl.DataFrame(schema=expected)

    # 2) Соберём DF из того, что реально пришло
    df = pl.DataFrame(rows)

    # 3) Добавим отсутствующие колонки как None нужного типа
    for col, dtype in expected.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=dtype).alias(col))

    # 4) Приведём типы и уберём дубли по id
    df = df.with_columns([
        pl.col("id").cast(pl.Utf8),
        pl.col("is_cyclic").cast(pl.Boolean, strict=False),
        pl.col("theme").cast(pl.Utf8),
        pl.col("priority_score").cast(pl.Float64, strict=False),
        pl.col("confidence").cast(pl.Float64, strict=False),
        pl.col("class").cast(pl.Utf8),
    ]).unique(subset=["id"], keep="last")

    return df

    df = pl.DataFrame(parsed).with_columns([
        pl.col("id").cast(pl.Utf8),
        pl.col("is_cyclic").cast(pl.Boolean, strict=False),
        pl.col("theme").cast(pl.Utf8),
        pl.col("priority_score").cast(pl.Float64, strict=False),
        pl.col("confidence").cast(pl.Float64, strict=False),
        pl.col("class").cast(pl.Utf8),      # ← ЯВНО кастуем класс
    ])
    return df.unique(subset=["id"], keep="first")


async def classify_all_batches_return_full(user_id: int, giga:GigaChat, batch_size: int = 20) -> pl.DataFrame:
    """
    Прогоняет ВСЕ факты пользователя через LLM батчами и возвращает
    ИСХОДНУЮ таблицу с добавленными колонками меток:
    ['is_cyclic','theme','priority_score','confidence','class'].
    """
    # 1) исходная таблица
    df_all = get_df_from_rank(user_id=user_id)
    if df_all.is_empty():
        return df_all

    # 2) разобьём на батчи
    facts = df_all.select(['id', 'content', 'date', 'duration', 'days_left']).to_dicts()
    batches = list(chunked(facts, batch_size))
    if not batches:
        return df_all

    # 3) вызовы модели по батчам
    # from langchain_openai import ChatOpenAI
    # from langchain_core.messages import SystemMessage, HumanMessage
    # base_url = os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
    # api_key = os.getenv("LMSTUDIO_API_KEY", "lm-studio")
    # model = os.getenv('LMSTUDIO_MODEL', "qwen/qwen3-4b-2507")
    # temperature = 0.2
    llm = giga
    # llm = ChatOpenAI(
    #     base_url=base_url,
    #     api_key=api_key,
    #     temperature=temperature,
    #     model=model
    # )
    labels_parts: List[pl.DataFrame] = []

    for batch in batches:
        blocks: List[str] = []
        for rec in batch:
            blocks.append(
                f"ид факта: {rec['id']}\n"
                f"Факт: {rec['content']}\n"
                f"Дата: {rec['date']}\n"
                f"Длительность (в месяцах): {rec['duration']}\n"
                f"Количество дней до истечения: {rec['days_left']}\n"
                f"---"
            )
        payload = _build_payload(blocks)

        resp = await llm.achat(payload)
        # resp_msg = await llm.ainvoke([
        #     SystemMessage(content=CLASSIFIER_PROMPT),   # системная роль
        #     HumanMessage(content=payload.replace(CLASSIFIER_PROMPT, "")),  # в human кладём только факты
        # ])
        # raw = resp_msg.content
        raw = resp.choices[0].message.content

        parsed = _extract_json_array(raw)              # -> List[Dict]
        labels_df = _labels_df_from_parsed(parsed)     # гарантирует схему
        if not labels_df.is_empty():
            labels_parts.append(labels_df)

    # 4) склейка всех меток и join к исходной таблице
    if labels_parts:
        labels_total = pl.concat(labels_parts, how="vertical_relaxed") \
                         .unique(subset=["id"], keep="last")
        full_df = df_all.join(labels_total, on="id", how="left")
    else:
        # если меток нет, добавим пустые колонки для совместимости
        full_df = df_all.with_columns([
            pl.lit(None, dtype=pl.Boolean).alias("is_cyclic"),
            pl.lit(None, dtype=pl.Utf8).alias("theme"),
            pl.lit(None, dtype=pl.Float64).alias("priority_score"),
            pl.lit(None, dtype=pl.Float64).alias("confidence"),
            pl.lit(None, dtype=pl.Utf8).alias("class"),
        ])

    return full_df


if __name__ == "__main__":
    import asyncio

    async def _run():
        final_df = await classify_all_batches_return_full(user_id=3, batch_size=20)
        # Покажем ключевые поля для проверки
        print(final_df.sort('priority_score'))
        final_df.write_parquet('classified_facts.parquet')


    asyncio.run(_run())