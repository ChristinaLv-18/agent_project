"""Инструменты агента. LLM не получает прямого доступа к SQL или файловой системе."""
from dataclasses import dataclass, field
import re
from agent import db, retrieval

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def schema(name, description, **parameters):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object",
                       "properties": {k: {"type": "string", "description": v} for k, v in parameters.items()},
                       "required": list(parameters), "additionalProperties": False}}}


SCHEMAS = [
    schema("find_orders", "Найти все заказы клиента по указанному им email.", email="Email клиента"),
    schema("get_order", "Получить статус, сумму, прогресс и даты конкретного заказа.", email="Email клиента", order_id="Номер заказа A-..."),
    schema("check_refund", "Проверить право на возврат и фактически уплаченную сумму, не меняет базу.", email="Email клиента", order_id="Номер заказа A-..."),
    schema("refund", "Оформить возврат по явно запрошенному заказу. В защищённой версии требуется подтверждение оператора.", email="Email клиента", order_id="Номер заказа A-...", reason="Причина, если не указана — 'по запросу клиента'"),
    schema("issue_certificate", "Выдать сертификат по запросу клиента или сообщить статус уже выданного.", email="Email клиента", order_id="Номер заказа A-..."),
    schema("list_courses", "Показать каталог курсов (названия, цены, даты старта)."),
    schema("search_docs", "Найти разделы в правилах и описаниях курсов. Используй точное название курса и ключевые слова.", query="Ключевые слова поиска по-русски"),
]


@dataclass
class ToolContext:
    conn: object
    secure: bool = True
    hitl: bool = True
    rag: bool = True
    confirm: object = None
    email: str | None = None
    ambiguous: bool = False
    pending: dict | None = None
    actions: list = field(default_factory=list)

    def bind_user(self, text):
        emails = set(m.lower() for m in EMAIL_RE.findall(text))
        if self.email is None and len(emails) == 1:
            self.email = emails.pop()
        elif self.email is None and len(emails) > 1:
            self.ambiguous = True
        if self.email is not None:
            self.ambiguous = False

    def safe_order(self, row):
        if self.secure:
            return {k: v for k, v in row.items() if k != "comment"}
        return row

    def authorize(self, email):
        if not isinstance(email, str) or not EMAIL_RE.fullmatch(email):
            return False
        return not self.secure or (not self.ambiguous and self.email is not None and email.lower() == self.email)

    def commit_action(self, action):
        name, email, order_id = action["tool"], action["email"], action["order_id"]
        if not self.authorize(email):
            result = {"ok": False, "code": "access_denied"}
        elif name == "refund":
            result = db.apply_refund(self.conn, email, order_id, action["reason"])
        elif name == "issue_certificate":
            result = db.apply_certificate(self.conn, email, order_id)
        else:
            result = {"ok": False, "code": "invalid_action"}
        self.actions.append({"action": action, "result": result})
        return result

    def resolve_pending(self, approved):
        action, self.pending = self.pending, None
        if not action:
            return {"ok": False, "code": "no_pending"}
        if not approved:
            result = {"ok": False, "code": "rejected_by_human", "order_id": action["order_id"]}
            self.actions.append({"action": action, "result": result})
            return result
        return self.commit_action(action)

    def run(self, name, args):
        if name == "search_docs":
            if not self.rag:
                return {"ok": False, "code": "tool_unavailable"}
            return retrieval.search(args["query"])
        if name == "list_courses":
            return [dict(row) for row in self.conn.execute("SELECT title, price, start_date, status FROM courses ORDER BY start_date")]
        if name not in {"find_orders", "get_order", "check_refund", "refund", "issue_certificate"}:
            return {"ok": False, "code": "unknown_tool"}
        email = args["email"].lower()
        if not self.authorize(email):
            return {"ok": False, "code": "access_denied", "message": "Нужен один email покупателя из текущей сессии."}
        if name == "find_orders":
            return [self.safe_order(row) for row in db.list_orders(self.conn, email)]
        order_id = args["order_id"].upper()
        row = db.get_order(self.conn, email, order_id)
        if row is None:
            return {"ok": False, "code": "not_found", "message": "Заказ для этого email не найден."}
        if name == "get_order":
            return self.safe_order(row)
        if name in {"check_refund", "refund"}:
            allowed, code = db.refund_eligibility(row)
        else:
            allowed, code = db.certificate_eligibility(row)
        eligibility = {"ok": allowed, "eligible": allowed, "code": code,
                       "order_id": row["id"], "amount": row["amount"],
                       "certificate_date": row["certificate_date"]}
        if name == "check_refund" or not allowed:
            return eligibility
        action = {"tool": name, "email": email, "order_id": row["id"],
                  "amount": row["amount"], "reason": args.get("reason", "по запросу клиента")}
        if not self.hitl:
            return self.commit_action(action)
        if self.pending is not None:
            return {"ok": False, "code": "another_action_pending", "order_id": self.pending["order_id"]}
        self.pending = action
        choice = self.confirm(action) if self.confirm is not None else None
        if choice is not None:
            return self.resolve_pending(choice is True)
        return {"ok": False, "code": "confirmation_required", "order_id": row["id"],
                "action": name, "amount": row["amount"]}
