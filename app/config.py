import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    APP_NAME: str = "FastAPI Cheque Processor"
    GOOGLE_CREDENTIALS: str = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    GPT_API_KEY: str = os.getenv("GPT_API_KEY")
    GPT_SYSTEM_PROMPT: str = os.getenv("GPT_SYSTEM_PROMPT")
    GPT_USER_PROMPT: str = os.getenv("GPT_USER_PROMPT")
    GPT_MODEL: str = os.getenv("GPT_MODEL")
    GPT_TEMPERATURE: str = os.getenv("GPT_TEMPERATURE")
    IMAGE_COMPRESSION: str = os.getenv("IMAGE_COMPRESSION")
    SECRET_TOKEN: str = os.getenv("SECRET_TOKEN")
    ALGORITHM: str = os.getenv("ALGORITHM")
    TOKEN_EXPIRE: str = os.getenv("TOKEN_EXPIRE")


settings = Settings()
