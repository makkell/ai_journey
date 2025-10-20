from typing import Optional

import numpy as np
import polars as pl
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import logging
import math

from datetime import date as _pydate

logger = logging.getLogger(__name__)

def _exp_decay(x: float, rate: float) -> float:
    return float(math.exp(-rate * max(0.0, x)))



class Reranker:
    def __init__(
        self,
        encoder_model: SentenceTransformer,
        history_df: pl.DataFrame,
        facts_df: pl.DataFrame,
    ):
        self.encoder = encoder_model
        self._history = history_df
        self._facts_db = facts_df

    def _get_context_table(self, user_id: int) -> pl.DataFrame:
        """
        Возвращает 'uf' — таблицу фактов пользователя с временными признаками,
        но БЕЗ скоринга и сортировки. Это то, что можно отдавать LLM/другим функциям.
        """
        fact_ids = (
            self._history
            .filter(pl.col("user_id") == user_id)
            .select("fact_id")
            .to_series()
            .to_list()
        )

        uf = self._facts_db.filter(pl.col("id").is_in(fact_ids))
        if uf.height == 0:
            return uf

        # date_parsed
        if uf.schema.get("date") != pl.Date:
            uf = uf.with_columns(
                pl.col("date").str.strptime(pl.Date, strict=False).alias("date_parsed")
            )
        else:
            uf = uf.with_columns(pl.col("date").alias("date_parsed"))

        # duration_i -> expiry_date
        uf = uf.with_columns(
            pl.col("duration").cast(pl.Int32).fill_null(0).alias("duration_i")
        ).with_columns(
            pl.when(pl.col("date_parsed").is_not_null())
              .then(pl.col("date_parsed").dt.offset_by(pl.format("{}mo", pl.col("duration_i"))))
              .otherwise(None)
              .alias("expiry_date")
        )

        # days_left / age_days
        _today = _pydate.today()
        uf = uf.with_columns([
            pl.when(pl.col("expiry_date").is_not_null())
              .then((pl.col("expiry_date") - pl.lit(_today)).dt.total_days())
              .otherwise(None).alias("days_left"),
            pl.when(pl.col("date_parsed").is_not_null())
              .then((pl.lit(_today) - pl.col("date_parsed")).dt.total_days())
              .otherwise(None).alias("age_days"),
        ])

        # фильтры «давности» и «грейса»
        GRACE_DAYS = 100
        MAX_AGE = 100
        uf = uf.filter(
            pl.when(pl.col("age_days").is_not_null())
              .then(pl.col("age_days") <= MAX_AGE)
              .otherwise(True)
        ).filter(pl.col("days_left") >= -GRACE_DAYS)

        return uf
    
    def rerank(
        self,
        query: str,
        user_id: str,
        topk: Optional[int] = None,
    ) -> pl.DataFrame:
        """
        Формирует эмбеддинг запроса, берёт контекстную таблицу (uf),
        считает косинус, ранжирует и возвращает top-k.
        """
        uf = self._get_context_table(user_id)
        if uf.height == 0:
            return uf

        # эмбеддинг запроса + матрица эмбеддингов фактов
        query_emb = self.encoder.encode([query], prompt_name="search_query")

        # защитимся от пустых/сломанных эмбеддингов
        if "embedding" not in uf.columns or uf["embedding"].null_count() > 0:
            raise ValueError("В uf отсутствуют валидные эмбеддинги 'embedding'.")

        emb_matrix = np.vstack(uf["embedding"].to_list())
        scores = cosine_similarity(query_emb.reshape(1, -1), emb_matrix).ravel()

        if not topk:
            topk = len(uf)

        ranked = (
            uf.with_columns(pl.Series("score", scores))
              .sort("score", descending=True)
              .head(topk)
        )
        return ranked

