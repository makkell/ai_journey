class Config:

    #настройки моделей
    GIGACHAT_MODEL: str = "GigaChat-2"
    GIGACHAT_VERIFY_SSL: bool = False
    GIGACHAT_PROFANITY_CHECK: bool = False
    MAX_TOKENS: int = 4000
    TEMPERATURE: float = 0.2


    # модель для эмбеддингов
    EMBEDDING_MODEL_NAME: str = "ai-forever/FRIDA"

    #Пути к данным
    HISTORY_PATH: str = "data/histories.parquet"
    FACTS_DB_PATH: str = "data/facts_db.parquet"