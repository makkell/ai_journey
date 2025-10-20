import os
from dotenv import load_dotenv
from gigachat import GigaChat

load_dotenv()
api_key = os.getenv("GIGACHAT_API_KEY")
