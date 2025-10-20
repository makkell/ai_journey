import polars as pl
from sentence_transformers import SentenceTransformer
from gigachat import GigaChat
from .prompts import RAG_PROMPT
from .reranker import Reranker
from .llm_classifer import classify_all_batches_return_full
from .llm_classifer import CLASS_DICT


class Solution:
    """
    Solution class to answer questions about user.
    """
    def __init__(
        self,
        giga: GigaChat,
        encoder: SentenceTransformer,
        history_df: pl.DataFrame,
        facts_db: pl.DataFrame
    ) -> None:
        """
        Args:
            giga (gigachat.GigaChat): Instance of GigaChat API model.
            encoder (sentence_transformers.SentenceTransformer): Encoder model.
            history_df (pl.DataFrame): Polars dataframe with histories.
            facts_db (pl.DataFrame): Polars dataframe with facts info.
        """
        self._llm = giga
        self._reranker = Reranker(
            encoder_model=encoder, 
            history_df=history_df, 
            facts_df=facts_db
        )
        self._prompt = RAG_PROMPT
        self._topk_facts = 40
    
    def _fact_cat(self, days_left):
        if  0 < days_left < 30:
            return "СРОЧНО"
        elif days_left > 0:
            return "АКТУАЛЬНО"
        else:
            return "РЕЗЕРВ"

    async def _get_facts_cat(self, user_id: int, llm: GigaChat) -> pl.DataFrame:
        """Классифицирует факты пользователя по категориям
          и возвращает словарь с датафреймами по категориям.
        """
        df_facts: pl.DataFrame = await classify_all_batches_return_full(user_id=user_id, giga=llm, batch_size=30)
        df_dict_facts = {key:None for key, value in CLASS_DICT.items()}
        for name_class in CLASS_DICT:
            df_class = df_facts.filter(pl.col('class') == name_class).sort('priority_score', descending=True)
            size_facts = round(CLASS_DICT[name_class] * self._topk_facts)
            df_dict_facts[name_class] = df_class[:size_facts]
        
        return df_dict_facts

    async def _get_ranked_facts(self, user_id: int, question: str) -> str:
        reranked_facts = self._reranker.rerank(query=question, user_id=user_id, topk=self._topk_facts)

        df_dict_facts = await self._get_facts_cat(user_id=user_id, llm=self._llm)
        fresh_df = (
            reranked_facts
            .sort("days_left", descending=True)
            .with_columns(pl.lit("Свежие").cast(pl.Utf8).alias("class"))
        )
        size_fresh = round(CLASS_DICT["Свежие"] * self._topk_facts)
        df_dict_facts["Свежие"] = fresh_df[:size_fresh]

        # print(df_dict_facts)
        out_lines = []

        # Форматируем факты в удобочитаемый вид передаем в LLM факты с указанием даты и длительности
        # чтобы LLM мог учитывать временной контекст
        for name, df in df_dict_facts.items():
            for rec in df.to_dicts():
                content = rec['content']
                class_fact = rec['class']
                out_lines.append(f" \
                                    Факт: {content} \n \
                                    Класс факта: {class_fact} \n \
                                    Дата начала факта: {rec['date']} \n \
                                    Длительность (в месяцах): {rec['duration']} \n \
                                ")
        print(df_dict_facts)
                
        relevant_facts_content = out_lines
        # print(relevant_facts_content)
        return "\n".join(relevant_facts_content)

    async def answer(self, user_id: str, question: str) -> str:
        """Async method to answer question about user.
        Args:
            user_id (str) User ID
            question (str) Question
        
        Returns:
            str: Answer
        """
        relevant_facts_str = await self._get_ranked_facts(user_id, question)
        payload = self._prompt.format(query=question, facts=relevant_facts_str)
        print(payload)
        resp = await self._llm.achat(
            payload,
        )
        return resp.choices[0].message.content
