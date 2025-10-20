import polars as pl
import os
import asyncio

from gigachat import GigaChat
from sentence_transformers import SentenceTransformer
from dotenv  import load_dotenv

from .reranker import Reranker
from .prompts import RAG_PROMPT
from .solution import Solution
from .config import Config

load_dotenv()
config = Config()

def build_clients():
    
    # данные
    history_df = pl.read_parquet('baseline/submission/data/user_history.parquet')
    facts_df = pl.read_parquet('baseline/submission/data/facts_db.parquet')
    # енкодер
    encoder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    # LLM
    api_giga = os.getenv('GIGACHAT_API_KEY')
    giga = GigaChat(
        model=config.GIGACHAT_MODEL,
        credentials=api_giga,
        verify_ssl_certs=False,
    )

    return giga, encoder, history_df, facts_df


# rank = Reranker(encoder_model=model_embbending, history_df=history_df, facts_df=facts_df)

# res = rank.rerank(query="На что ты планируешь потратить деньги", user_id=3, topk=30)

async def main():
    giga, encoder, history_df, facts_df = build_clients()

    # Можно передать любой свой промпт:
    #   prompt=PERSONALIZED_PROMPT.format(...)  # если хочешь динамически
    sol = Solution(
        giga=giga,
        encoder=encoder,
        history_df=history_df,
        facts_db=facts_df,
    )

    # Тестовый вопрос
    user_id = 3  # строкой безопаснее; если у тебя числовой user_id, тоже сработает
    question = "На что ты планируешь потратить деньги?"

    # Вызов async-метода
    answer = await sol.answer(user_id=user_id, question=question)
    print("\n=== ANSWER ===\n", answer)

    # Дополнительно: можешь посмотреть top-k факты
    # res = sol._get_ranked_facts(user_id=user_id, question=question)
    # print(res)

if __name__ == "__main__":
    asyncio.run(main())