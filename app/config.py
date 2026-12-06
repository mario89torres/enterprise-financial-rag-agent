import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
    
    data_raw_dir: str = os.getenv("DATA_RAW_DIR", "./data/raw_docs")
    data_processed_dir: str = os.getenv("DATA_PROCESSED_DIR", "./data/processed")

    gemini_model_name: str = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")
    model_name: str = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
