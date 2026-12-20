"""Минимальный клиент OpenAI-compatible API, как на семинаре."""
import json
import os
import urllib.request
from urllib.error import HTTPError, URLError
from pathlib import Path


def load_env():
    path = Path(__file__).resolve().parents[1] / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


class LLMClient:
    def __init__(self):
        load_env()
        self.base_url = os.getenv("LLM_BASE_URL", "http://10.0.42.1:8082/v1").rstrip("/")
        self.api_key = os.getenv("LLM_API_KEY", "EMPTY")
        self.model = os.getenv("LLM_MODEL", "qwen3.6-27b")
        self.timeout = float(os.getenv("LLM_TIMEOUT", "90"))
        self.disable_thinking = os.getenv("LLM_DISABLE_THINKING", "1") == "1"

    def chat(self, messages, tools=None):
        body = {"model": self.model, "messages": messages, "temperature": 0.2,
                "max_tokens": 1500}
        if tools:
            body["tools"] = tools
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except (HTTPError, URLError, TimeoutError) as err:
            raise ConnectionError(f"Ошибка обращения к LLM: {err}") from err
