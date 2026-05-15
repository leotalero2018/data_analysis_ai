from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    openai_api_key: str
    google_api_key: str = ""
    e2b_api_key: str
    langfuse_public_key: str
    langfuse_secret_key: str
    langfuse_host: str = "https://cloud.langfuse.com"
    files_dir: str
    session_secret: str
    session_cookie_name: str = "deep_agent_session"
    session_cookie_expiry_days: int = 7

    default_model: str = "openai:gpt-4o-mini"
    max_spawns_per_turn: int = 5
    e2b_exec_timeout_seconds: int = 60
    turn_timeout_seconds: int = 300


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
