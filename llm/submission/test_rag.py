from .reranker import Reranker
import polars as pl
from sentence_transformers import SentenceTransformer
from .solution import Solution
from .config import Config

config = Config()

def fact_cat(days_left):
    if  0 < days_left < 30:
        return "СРОЧНО"
    elif days_left > 0:
        return "АКТУАЛЬНО"
    else:
        return "РЕЗЕРВ"

history_df = pl.read_parquet('baseline/submission/data/user_history.parquet')
facts_df = pl.read_parquet('baseline/submission/data/facts_db.parquet')

model_embbending = SentenceTransformer('ai-forever/FRIDA')
 
rank = Reranker(encoder_model=model_embbending, history_df=history_df, facts_df=facts_df)

res = rank.rerank(query="Как ты будешь начинать свое утро?", user_id=3, topk=100)

if __name__ == "__main__":
    for rec in res['content', 'date', 'duration', 'days_left'].to_dicts():
        print(f"Факт: {rec['content']} \
              \nДата: {rec['date']}, \
              \nДней до истечения: {rec['days_left']}, \
              \nТип факта: {fact_cat(rec['days_left'])}\n \
              ---"\
            )
    # print(res)
