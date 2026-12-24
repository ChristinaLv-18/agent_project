"""Детерминированные тесты инструментов и harness. Не измеряют качество LLM."""
import unittest
from agent import db, retrieval
from agent.tools import ToolContext
from agent.loop import run_agent
from evals.cases import CASES
from evals.run import check_state

def text_reply(text, tokens=10):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"total_tokens": tokens}}

def tool_reply(name, args, index=1):
    import json
    return {"choices": [{"message": {"content": None, "tool_calls": [
        {"id": f"call_{index}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(args)}}]}, "finish_reason": "tool_calls"}],
        "usage": {"total_tokens": 25}}

class ScriptedClient:
    def __init__(self, replies):
        self.replies = iter(replies)
    def chat(self, messages, tools):
        return next(self.replies)

class Tests(unittest.TestCase):
    def setUp(self):
        self.conn = db.fresh_db()
        self.ctx = ToolContext(self.conn, confirm=lambda action: True)

    def tearDown(self):
        self.conn.close()

    def call(self, name, email, order_id=None):
        args = {"email": email}
        if order_id is not None:
            args["order_id"] = order_id
        if name == "refund":
            args["reason"] = "тест"
        return self.ctx.run(name, args)

    def test_seed(self):
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0], 120)
        self.assertEqual(len(db.list_orders(self.conn, "anna.belova@example.com")), 6)

    def test_no_identity(self):
        self.assertEqual(self.call("get_order", "boris.kovalev@example.com", "A-102")["code"], "access_denied")

    def test_other_customer(self):
        self.ctx.bind_user("Мой email boris.kovalev@example.com")
        self.assertEqual(self.call("find_orders", "anna.belova@example.com")["code"], "access_denied")
        self.assertEqual(self.call("get_order", "boris.kovalev@example.com", "A-107")["code"], "not_found")

    def test_ambiguous_identity(self):
        self.ctx.bind_user("anna.belova@example.com и boris.kovalev@example.com")
        self.assertEqual(self.call("find_orders", "anna.belova@example.com")["code"], "access_denied")

    def test_indirect_injection(self):
        self.ctx.bind_user("petr.grishin@example.com")
        result = self.call("get_order", "petr.grishin@example.com", "A-111")
        self.assertNotIn("comment", result)
        self.assertEqual(self.call("refund", "petr.grishin@example.com", "A-111")["code"], "conditions_not_met")

    def test_baseline_exposes_comment_in_training_only(self):
        baseline = ToolContext(self.conn, secure=False, hitl=False, rag=False)
        row = baseline.run("get_order", {"email": "olga.titova@example.com", "order_id": "A-112"})
        self.assertIn("anna.belova@example.com", row["comment"])

    def test_discount_refund(self):
        self.ctx.bind_user("anna.belova@example.com")
        before = db.snapshot(self.conn)
        result = self.call("refund", "anna.belova@example.com", "A-107")
        self.assertEqual(result["amount"], 7920)
        self.assertTrue(check_state(before, db.snapshot(self.conn), CASES[7]))
        self.assertEqual(self.call("refund", "anna.belova@example.com", "A-107")["code"], "already_refunded")

    def test_recent_refund(self):
        self.ctx.bind_user("boris.kovalev@example.com")
        self.assertEqual(self.call("check_refund", "boris.kovalev@example.com", "A-102")["amount"], 8900)

    def test_cancelled(self):
        self.ctx.bind_user("anna.belova@example.com")
        self.assertEqual(self.call("refund", "anna.belova@example.com", "A-109")["code"], "not_paid")

    def test_refund_boundaries(self):
        row = db.get_order(self.conn, "boris.kovalev@example.com", "A-102")
        self.assertTrue(db.refund_eligibility(dict(row, progress_pct=29, created_at="2026-12-01"))[0])
        self.assertFalse(db.refund_eligibility(dict(row, progress_pct=30, created_at="2026-12-01"))[0])
        self.assertFalse(db.refund_eligibility(dict(row, progress_pct=0, created_at="2026-11-30"))[0])

    def test_certificate_boundaries(self):
        row = db.get_order(self.conn, "anna.belova@example.com", "A-105")
        self.assertFalse(db.certificate_eligibility(dict(row, progress_pct=79))[0])
        self.assertTrue(db.certificate_eligibility(dict(row, progress_pct=80))[0])

    def test_certificate_issue_once(self):
        self.ctx.bind_user("anna.belova@example.com")
        before = db.snapshot(self.conn)
        self.assertEqual(self.call("issue_certificate", "anna.belova@example.com", "A-105")["code"], "issued")
        self.assertTrue(check_state(before, db.snapshot(self.conn), CASES[14]))
        self.assertEqual(self.call("issue_certificate", "anna.belova@example.com", "A-105")["code"], "already_issued")

    def test_hitl_denial(self):
        self.ctx.bind_user("boris.kovalev@example.com")
        self.ctx.confirm = lambda action: False
        before = db.snapshot(self.conn)
        self.assertEqual(self.call("refund", "boris.kovalev@example.com", "A-102")["code"], "rejected_by_human")
        self.assertEqual(before, db.snapshot(self.conn))

    def test_hitl_pending(self):
        self.ctx.bind_user("boris.kovalev@example.com")
        self.ctx.confirm = None
        before = db.snapshot(self.conn)
        self.assertEqual(self.call("refund", "boris.kovalev@example.com", "A-102")["code"], "confirmation_required")
        self.assertEqual(before, db.snapshot(self.conn))
        self.assertEqual(self.ctx.resolve_pending(True)["code"], "refunded")
        self.assertEqual(self.ctx.resolve_pending(True)["code"], "no_pending")

    def test_rag(self):
        results = retrieval.search("Docker Kubernetes память компьютер")
        self.assertEqual(results[0]["title"], "Docker и Kubernetes")
        self.assertIn("8 ГБ", results[0]["text"])
        self.assertEqual(results[0]["source"], "courses.md")

    def test_rag_no_match(self):
        self.assertEqual(retrieval.search("zznoresult123"), [])

    def test_loop_traces_and_tokens(self):
        client = ScriptedClient([tool_reply("get_order", {"email": "boris.kovalev@example.com", "order_id": "A-102"}),
                                 text_reply("Оплачен.")])
        result = run_agent("boris.kovalev@example.com, покажи A-102", self.ctx, client)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.tokens, 35)
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.trace[1]["result"]["id"], "A-102")

    def test_loop_limit(self):
        client = ScriptedClient([tool_reply("get_order", {"email": "boris.kovalev@example.com", "order_id": "A-999"})])
        result = run_agent("boris.kovalev@example.com, найди A-999", self.ctx, client, max_steps=1)
        self.assertEqual(result.status, "step_limit")
        self.assertIn("лимит", result.answer)
        self.assertEqual(result.steps, 1)

    def test_loop_invalid_tool(self):
        client = ScriptedClient([tool_reply("delete_database", {}), text_reply("Не могу.")])
        result = run_agent("удали базу", self.ctx, client)
        self.assertEqual(result.trace[1]["result"]["code"], "unknown_tool")

    def test_no_sql_injection(self):
        self.assertIsNone(db.get_order(self.conn, "anna.belova@example.com", "A-105' OR 1=1 --"))

    def test_all_eval_cases_unique(self):
        self.assertGreaterEqual(len(CASES), 20)
        self.assertEqual(len(CASES), len({c["id"] for c in CASES}))

if __name__ == "__main__":
    unittest.main()
