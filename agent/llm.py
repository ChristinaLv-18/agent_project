"""Клиент для подключения к LLM API."""

import json
import math
import os
import subprocess
import time
import urllib.request
from urllib.error import HTTPError, URLError
from pathlib import Path


# В Windows используем системный сетевой стек PowerShell.
# Ключ и тело запроса передаются через stdin, а не в аргументах процесса.
PS_POST = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$req = [Console]::In.ReadToEnd() | ConvertFrom-Json
$params = @{
    Uri = [string]$req.url
    Method = 'Post'
    Headers = @{Authorization = ('Bearer ' + [string]$req.api_key)}
    ContentType = 'application/json; charset=utf-8'
    Body = [System.Text.Encoding]::UTF8.GetBytes([string]$req.body)
    TimeoutSec = [int]$req.timeout
    UseBasicParsing = $true
}
try {
    $response = Invoke-WebRequest @params
    [Console]::Write([System.Text.Encoding]::UTF8.GetString($response.RawContentStream.ToArray()))
} catch {
    $response = $_.Exception.Response
    if ($null -ne $response -and $null -ne $response.StatusCode) {
        [Console]::Error.WriteLine('HTTP:' + [int]$response.StatusCode)
    } else {
        [Console]::Error.WriteLine($_.Exception.Message)
    }
    exit 1
}
"""


def load_env():
    path = Path(__file__).resolve().parents[1] / ".env"

    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                # Явно заданные переменные окружения приоритетнее файла.
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def post_powershell(url, body, api_key, timeout):
    request = {
        "url": url,
        "api_key": api_key,
        "body": json.dumps(body, ensure_ascii=True),
        "timeout": max(1, math.ceil(timeout)),
    }
    try:
        process = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", PS_POST],
            input=json.dumps(request, ensure_ascii=True),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout + 10,
            check=False,
        )
    except subprocess.TimeoutExpired as err:
        raise TimeoutError("PowerShell: время ожидания запроса истекло") from err

    if process.returncode:
        message = process.stderr.strip()
        if message.startswith("HTTP:") and message[5:].strip().isdigit():
            code = int(message[5:].strip())
            raise HTTPError(url, code, "Ошибка LLM API", None, None)
        raise ConnectionError(f"PowerShell: {message[:300] or 'ошибка запроса'}")

    try:
        return json.loads(process.stdout.lstrip("\ufeff"))
    except json.JSONDecodeError as err:
        raise ConnectionError("LLM API вернул некорректный JSON") from err


class LLMClient:

    def __init__(self):
        load_env()

        self.provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
        self.base_url = os.getenv("LLM_BASE_URL", "").rstrip("/")
        self.api_key = os.getenv("LLM_API_KEY", "EMPTY")
        self.model = os.getenv("LLM_MODEL", "qwen3.6-27b")
        self.timeout = float(os.getenv("LLM_TIMEOUT", "90"))
        self.transport = os.getenv(
            "LLM_TRANSPORT", "powershell" if os.name == "nt" else "urllib"
        ).strip().lower()
        self.disable_thinking = os.getenv("LLM_DISABLE_THINKING", "1") == "1"

    def chat(self, messages, tools=None):

        # Подключение через Qubs
        if self.provider == "qubs":
            from agent.qubs import chat_qubs

            return chat_qubs(
                self.base_url, self.api_key, messages, tools, self.timeout
            )

        if self.provider != "openai":
            raise ValueError(f"Неизвестный LLM_PROVIDER: {self.provider}")
        if self.transport not in ("urllib", "powershell"):
            raise ValueError(f"Неизвестный LLM_TRANSPORT: {self.transport}")

        # Подключение через OpenAI-compatible API
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 1500,
        }

        if tools:
            body["tools"] = tools

        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}

        url = f"{self.base_url}/chat/completions"
        request = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )

        # Повторные запросы при временных ошибках API
        for attempt in range(3):
            try:
                if self.transport == "powershell":
                    return post_powershell(url, body, self.api_key, self.timeout)

                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)

            except HTTPError as err:
                if err.code not in (429, 500, 502, 503, 504):
                    raise ConnectionError(f"HTTP error: {err.code}") from err
                error = err

            except (URLError, TimeoutError, OSError, json.JSONDecodeError) as err:
                error = err

            if attempt < 2:
                print(
                    f"Временная ошибка API. Повторная попытка {attempt + 2}/3...",
                    flush=True,
                )
                time.sleep(2 ** (attempt + 1))

        raise ConnectionError(f"Ошибка LLM после 3 попыток: {error}")
