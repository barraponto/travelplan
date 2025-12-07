from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict()

    groq_base_model: str = Field(default="groq:llama-3.1-8b-instant")
    groq_advanced_model: str = Field(default="groq:llama-3.3-70b-versatile")
    groq_api_key: str = Field(default="")
