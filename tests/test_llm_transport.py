"""Проверки клиента LLM без сетевых запросов."""

import json
import os
import unittest
from subprocess import CompletedProcess
from unittest.mock import patch
from agent.llm import LLMClient

CONFIG = {
    "LLM_PROVIDER": "openai",
    "LLM_BASE_URL": "http://example.test/v1",
    "LLM_API_KEY": "test-key",
    "LLM_MODEL": "qwen3.6-27b",
    "LLM_TRANSPORT": "powershell",
    "LLM_DISABLE_THINKING": "1",}

RESPONSE = {
    "choices": [{"message": {"role": "assistant", "content": "Сумма: 7920 ₽"}}],
    "usage": {"total_tokens": 23},}

def reply(response=RESPONSE):
    return CompletedProcess([], 0, json.dumps(response, ensure_ascii=False), "")

class TestLLMTransport(unittest.TestCase):

    def setUp(self):
        env = patch.dict(os.environ, CONFIG, clear=True)
        env.start()
        self.addCleanup(env.stop)
        loader = patch("agent.llm.load_env")
        loader.start()
        self.addCleanup(loader.stop)

    def test_native_tool_schema_and_usage(self):
        tools = [{"type": "function", "function": {"name": "get_order"}}]
        messages = [{"role": "user", "content": "Сколько стоит заказ?"}]
        with patch("agent.llm.subprocess.run", return_value=reply()) as run:
            self.assertEqual(LLMClient().chat(messages, tools), RESPONSE)

        request = json.loads(run.call_args.kwargs["input"])
        payload = json.loads(request["body"])
        self.assertEqual(request["url"], "http://example.test/v1/chat/completions")
        self.assertEqual(payload["messages"], messages)
        self.assertEqual(payload["tools"], tools)
        self.assertNotIn(CONFIG["LLM_API_KEY"], " ".join(run.call_args.args[0]))

    def test_unauthorized_not_retried(self):
        error = CompletedProcess([], 1, "", "HTTP:401")
        with patch("agent.llm.subprocess.run", return_value=error) as run:
            with self.assertRaisesRegex(ConnectionError, "401"):
                LLMClient().chat([{"role": "user", "content": "OK"}])
        self.assertEqual(run.call_count, 1)

    def test_temporary_error_retried(self):
        error = CompletedProcess([], 1, "", "HTTP:503")
        with patch("agent.llm.subprocess.run", side_effect=[error, reply()]) as run:
            with patch("agent.llm.time.sleep"):
                self.assertEqual(
                    LLMClient().chat([{"role": "user", "content": "OK"}]),
                    RESPONSE,)
        self.assertEqual(run.call_count, 2)

    def test_qubs_provider(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "qubs"}):
            with patch("agent.qubs.chat_qubs", return_value=RESPONSE) as chat:
                self.assertEqual(
                    LLMClient().chat([{"role": "user", "content": "OK"}]),
                    RESPONSE,)
        chat.assert_called_once()

if __name__ == "__main__":
    unittest.main()
