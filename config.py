import os

from dotenv import load_dotenv


load_dotenv()


class Settings:
    def __init__(self):
        self.openai_api_key: str | None = os.getenv("OPENAI_API_KEY")

        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set in environment variables.")

        self.openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        self.openai_temperature: float = float(
            os.getenv("OPENAI_TEMPERATURE", "0.5")
        )

        self.openai_max_tokens: int = int(
            os.getenv("OPENAI_MAX_TOKENS", "300")
        )


# create a single instance (singleton-like)
settings = Settings()