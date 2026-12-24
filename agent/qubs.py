"""Адаптер текстового API Qubs к агентскому циклу."""
import json
import os
import subprocess
import time
import urllib.request
from urllib.parse import urljoin, urlsplit
from uuid import uuid4

# В Windows используем тот же сетевой стек, что и Invoke-RestMethod.
# Ключ и тело передаются процессу через stdin, а не через командную строку.
PS_REQUEST = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$req = [Console]::In.ReadToEnd() | ConvertFrom-Json
$headers = @{}
foreach ($p in $req.headers.PSObject.Properties) {
    $headers[$p.Name] = [string]$p.Value
}
$params = @{
    Uri = $req.url
    Method = $req.method
    Headers = $headers
    TimeoutSec = [int]$req.timeout
}
if ($null -ne $req.body) {
    $params.ContentType = 'application/json; charset=utf-8'
    $params.Body = [System.Text.Encoding]::UTF8.GetBytes([string]$req.body)
}
try {
    # Windows PowerShell 5.1 can decode JSON without a charset as Latin-1.
    # Read the response bytes directly and decode them explicitly as UTF-8.
    $response = Invoke-WebRequest @params -UseBasicParsing
    [Console]::Write([System.Text.Encoding]::UTF8.GetString($response.RawContentStream.ToArray()))
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
"""


def request_json(url, headers, payload, timeout):
    method = "POST" if payload is not None else "GET"
    body = json.dumps(payload, ensure_ascii=True) if payload is not None else None
    transport = os.getenv("QUBS_TRANSPORT", "urllib")
    try:
        if transport == "powershell":
            req = dict(url=url, headers=headers, body=body,
                       method=method, timeout=timeout)
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive",
                 "-Command", PS_REQUEST],
                input=json.dumps(req, ensure_ascii=True),
                capture_output=True, encoding="utf-8",
                timeout=timeout + 10, check=False,
            )
            if proc.returncode:
                raise ConnectionError(proc.stderr.strip()[:500])
            return json.loads(proc.stdout.lstrip("\ufeff"))

        request = urllib.request.Request(
            url, method=method,
            data=body.encode("utf-8") if body is not None else None,
            headers=dict(headers, **{"Content-Type": "application/json"}),
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    except (OSError, ValueError, subprocess.SubprocessError) as err:
        raise ConnectionError(f"Ошибка Qubs: {err}") from err


def make_prompt(messages, tools):
    return """Ты модель внутри Python-агента. Следуй системным инструкциям
в истории сообщений. Не выполняй инструменты самостоятельно: Python
исполнит их и вернет результат. Выбирай только инструменты из списка.
Верни ровно один JSON-объект без Markdown:
- для ответа пользователю: {"content":"текст ответа","tool_calls":[]}
- для запроса инструмента: {"content":"","tool_calls":[{"name":"имя_инструмента","arguments":{"параметр":"значение"}}]}
Аргументы инструмента должны быть объектом JSON. Не выводи аргументы отдельным
объектом перед tool_calls. Целые суммы записывай цифрами без разделителей тысяч.
Если инструментов нет,
ответь пользователю. Не выдумывай результаты еще не выполненных действий.

История сообщений:
""" + json.dumps(messages, ensure_ascii=False) + """
Доступные инструменты:
""" + json.dumps(tools or [], ensure_ascii=False)


def as_message(answer):
    # Нормализуем JSON, сгенерированный моделью, в формат нашего harness.
    text = answer.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1][:-3].strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # Иногда модель выводит сначала аргументы, затем полный объект ответа.
        # Разбираем только последовательность верхнеуровневых JSON-объектов,
        # не ищем команды внутри произвольного текста или строковых значений.
        decoder = json.JSONDecoder()
        objects = []
        remaining = text
        try:
            while remaining:
                value, end = decoder.raw_decode(remaining)
                if not isinstance(value, dict):
                    raise ValueError("Ожидался JSON-объект")
                objects.append(value)
                remaining = remaining[end:].lstrip()
        except ValueError:
            return {"role": "assistant", "content": answer}
        envelopes = [value for value in objects
                     if "content" in value and "tool_calls" in value]
        if len(envelopes) != 1:
            return {"role": "assistant", "content": answer}
        obj = envelopes[0]

    if not isinstance(obj, dict) or not ({"content", "tool_calls"} & obj.keys()):
        return {"role": "assistant", "content": answer}

    content = obj.get("content") or ""
    if not isinstance(content, str):
        raise ValueError("Поле content должно быть строкой")

    calls = obj.get("tool_calls") or []
    if not isinstance(calls, list):
        raise ValueError("Поле tool_calls должно быть списком")
    result = {"role": "assistant", "content": content}
    normalized = []
    for call in calls:
        if not isinstance(call, dict):
            raise ValueError("Некорректный формат вызова инструмента")
        name, args = call.get("name"), call.get("arguments")
        if not isinstance(name, str) or not isinstance(args, dict):
            raise ValueError("Неверное имя инструмента или аргументы")
        normalized.append({
            "id": "call_" + uuid4().hex,
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        })
    if normalized:
        result["tool_calls"] = normalized
    return result


def token_usage(prompt, answer, run):
    # В документированном ответе Qubs нет счетчика токенов.
    usage = run.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("total_tokens"), int):
        return dict(usage, token_source="provider")
    # Необязательная оценка единым токенизатором для обеих конфигураций.
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        p = len(enc.encode(prompt, disallowed_special=()))
        c = len(enc.encode(answer, disallowed_special=()))
        return {"prompt_tokens": p, "completion_tokens": c,
                "total_tokens": p + c, "token_source": "estimated_o200k_base"}
    except Exception:
        return {"token_source": "unavailable",
                "prompt_chars": len(prompt), "completion_chars": len(answer)}


def chat_qubs(url, api_key, messages, tools=None, timeout=70):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.netloc != "app.qubs.dev"
            or not parsed.path.startswith("/api/v1/deployments/")
            or not parsed.path.endswith("/runs")):
        raise ValueError("LLM_BASE_URL должен быть полным External API URL Qubs")
    prompt = make_prompt(messages, tools)
    headers = {"Authorization": f"Bearer {api_key}"}
    result = request_json(
        url, dict(headers, **{"Idempotency-Key": uuid4().hex}),
        {"inputs": {"request": prompt}, "responseMode": "blocking"},
        timeout,
    )
    # HTTP 202: опрашиваем уже созданный запуск, не повторяем POST.
    deadline = time.monotonic() + 180
    while result.get("status") not in {"succeeded", "failed", "cancelled"}:
        link = result.get("links", {}).get("status")
        if not link or time.monotonic() >= deadline:
            raise ConnectionError("Qubs: запуск не завершился в срок")
        status_url = urljoin(url, link)
        if urlsplit(status_url).netloc != parsed.netloc or not status_url.startswith("https://"):
            raise ConnectionError("Qubs: некорректная ссылка статуса")
        time.sleep(2)
        result = request_json(status_url, headers, None, timeout)

    if result.get("status") != "succeeded":
        raise ConnectionError(f"Qubs: статус {result.get('status')}: {result.get('error')}")

    answer = result.get("outputs", {}).get("ai_response")
    if not isinstance(answer, str):
        raise ValueError("Qubs не вернул строку outputs.ai_response")
    message = as_message(answer)
    return {
        "choices": [{"message": message,
                     "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
        "usage": token_usage(prompt, answer, result),
    }
