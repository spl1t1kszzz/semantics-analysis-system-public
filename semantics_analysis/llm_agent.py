import os
import time
from pathlib import Path
from typing import List

from openai import OpenAI

from semantics_analysis.config import load_config

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

MAX_RETRIES = 5
RETRY_DELAY_SECONDS = 2

def _default_model_from_config() -> str:
    for name in ('config.multiagent.yml', 'config.yml'):
        path = Path(name)
        if path.is_file():
            try:
                return load_config(str(path)).llm
            except ValueError:
                continue
    raise RuntimeError(
        "Модель LLM не задана. Укажите model= в LLMAgent или 'llm' в config.yml."
    )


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


def _get_anthropic_client():
    try:
        import anthropic
    except ImportError as error:
        raise RuntimeError("Для Claude установите пакет anthropic.") from error
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Задайте ANTHROPIC_API_KEY в файле .env или переменных окружения."
        )
    return anthropic.Anthropic(api_key=api_key)


class LLMAgent:
    def __init__(
            self,
            model: str = '',
    ):
        self.model = model or _default_model_from_config()
        self._use_anthropic = self.model.startswith('claude-')
        if self._use_anthropic:
            self.llm = _get_anthropic_client()
        else:
            self.llm = _get_openai_client()

    def __call__(self, prompt: str, stop_sequences: List[str], max_new_tokens: int) -> str:
        for attempt in range(MAX_RETRIES):
            try:
                if self._use_anthropic:
                    return self._call_anthropic(prompt, stop_sequences, max_new_tokens)
                return self._call_openai(prompt, max_new_tokens)
            except Exception as e:
                print(e)
                if attempt >= MAX_RETRIES - 1:
                    raise
                time.sleep(RETRY_DELAY_SECONDS * (attempt + 1))

    def _call_openai(self, prompt: str, max_new_tokens: int) -> str:
        messages = [{"role": "user", "content": prompt}]
        return self.llm.chat.completions.create(
            model=self.model,
            messages=messages,
            n=1,
            temperature=0,
            max_completion_tokens=max_new_tokens,
        ).choices[0].message.content.strip()

    def _call_anthropic(self, prompt: str, stop_sequences: List[str], max_new_tokens: int) -> str:
        kwargs = {
            "model": self.model,
            "max_tokens": max_new_tokens,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
        if stop_sequences:
            kwargs["stop_sequences"] = stop_sequences
        result = self.llm.messages.create(**kwargs)
        return result.content[0].text.strip()
