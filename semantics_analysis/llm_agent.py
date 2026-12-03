import os
from typing import List

from openai import OpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MAX_RETRIES = 52


def _get_openai_client():
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = os.environ.get("OPENAI_API_BASE", "").strip() or None
    if not api_key:
        raise RuntimeError(
            "Задайте OPENAI_API_KEY в файле .env или переменных окружения. "
            "Создайте .env по образцу .env.example и укажите ключ OpenAI."
        )
    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


class LLMAgent:
    def __init__(
            self,
            model: str = 'gpt-4o-mini',
            use_all_tokens: bool = False,
    ):
        self.model = model
        self.llm = _get_openai_client()
        self.use_all_tokens = use_all_tokens

    def __call__(self, prompt: str, stop_sequences: List[str], max_new_tokens: int) -> str:
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(MAX_RETRIES + 1):
            try:
                # Некоторые модели поддерживают только temperature по умолчанию.
                return self.llm.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    n=1,
                    max_completion_tokens=max_new_tokens,
                ).choices[0].message.content.strip()
            except Exception as error:
                print(error)
                if attempt == MAX_RETRIES:
                    raise
