"""Веб-чат магазина онлайн-курсов."""

import json
import sqlite3
from datetime import date

import streamlit as st

from agent.db import TODAY, seed
from agent.llm import LLMClient
from agent.loop import run_agent
from agent.tools import ToolContext


EXAMPLES = {
    "Мой заказ": "Я anna.belova@example.com. Сколько я заплатила по A-107?",
    "Возврат оплаты": (
        "Я anna.belova@example.com. Можно ли вернуть оплату за A-107? "
        "Пока не оформляй возврат."
    ),
    "О курсе": "Сколько оперативной памяти нужно для курса Docker и Kubernetes?",
}


def init_session():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    st.session_state.ctx = ToolContext(seed(conn))
    st.session_state.history = []
    st.session_state.chat = []
    st.session_state.last_trace = []
    st.session_state.last_result = None


def reset_session():
    st.session_state.ctx.conn.close()
    init_session()


def decision_message(result):
    code = result["code"]
    if code == "refunded":
        return (
            f"Возврат {result['amount']} ₽ по {result['order_id']} оформлен. "
            f"Срок: {result['payment_eta']}."
        )
    if code == "issued":
        return f"Сертификат по {result['order_id']} выдан {result['certificate_date']}."
    if code == "rejected_by_human":
        return "Оператор отклонил действие. Изменений в базе нет."
    return f"Действие не выполнено. Код результата: {code}."


def show_confirmation(ctx):
    action = ctx.pending
    refund = action["tool"] == "refund"

    with st.container(border=True):
        st.warning("Нужно подтверждение оператора", icon="⚠️")
        st.write(
            f"{'Возврат средств' if refund else 'Выдача сертификата'} · "
            f"заказ **{action['order_id']}**"
        )
        if refund:
            st.write(f"К возврату: **{action['amount']} ₽**")
        st.caption("До подтверждения данные заказа не меняются.")

        yes, no = st.columns(2)
        approved = yes.button("Подтвердить", type="primary", use_container_width=True)
        rejected = no.button("Отклонить", use_container_width=True)

    if approved or rejected:
        result = ctx.resolve_pending(approved)
        message = {"role": "assistant", "content": decision_message(result)}
        st.session_state.chat.append(message)
        st.session_state.history.append(message.copy())
        st.session_state.last_trace.append(
            {"type": "human_decision", "approved": approved, "result": result}
        )
        st.rerun()


TOOL_NAMES = {
    "find_orders": "Поиск заказов",
    "get_order": "Данные заказа",
    "check_refund": "Проверка условий возврата",
    "refund": "Оформление возврата",
    "issue_certificate": "Выдача сертификата",
    "list_courses": "Каталог курсов",
    "search_docs": "Поиск по документам",
}

RESULT_NAMES = {
    "access_denied": "Доступ отклонен",
    "not_found": "Заказ не найден",
    "course_not_started": "Курс еще не начался",
    "recent_payment_low_progress": "Условия возврата соблюдены",
    "conditions_not_met": "Условия возврата не соблюдены",
    "progress_below_80": "Прогресс ниже 80%",
    "not_paid": "Заказ не оплачен",
    "already_refunded": "Возврат уже оформлен",
    "already_issued": "Сертификат уже выдан",
    "confirmation_required": "Ожидает подтверждения",
    "rejected_by_human": "Отклонено оператором",
    "refunded": "Возврат оформлен",
    "issued": "Сертификат выдан",
    "eligible": "Условия соблюдены",
}

AVATARS = {"user": "👤", "assistant": "🎧"}

CSS = """
<style>
.block-container {
    max-width: 1400px;
    padding-top: 2.4rem;
    padding-bottom: 4rem;
}
.support-header {
    background: linear-gradient(110deg, #163C48 0%, #1E575D 68%, #258078 100%);
    color: #FFFFFF;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 1rem;
    border-radius: 16px;
    padding: 1.45rem 1.75rem;
    margin-bottom: 1.5rem;
}
.support-header .eyebrow {
    font-size: .83rem;
    color: #CDE7E3;
    margin-bottom: .4rem;
}
.support-header .heading {
    font-size: clamp(1.6rem, 3vw, 2.35rem);
    font-weight: 650;
    line-height: 1.18;
}
.support-header .date {
    background: #FFFFFF19;
    border: 1px solid #FFFFFF30;
    border-radius: 9px;
    padding: .5rem .85rem;
    font-size: .83rem;
    white-space: nowrap;
}
[data-testid="stChatMessage"] {
    border-radius: 12px;
}
</style>
"""


def format_amount(amount):
    return f"{amount:,}".replace(",", " ") if isinstance(amount, int) else str(amount)


def tool_description(event):
    result = event.get("result")
    if isinstance(result, list):
        if event.get("tool") == "search_docs":
            sources = sorted({row.get("source") for row in result
                              if isinstance(row, dict) and row.get("source")})
            text = f"Найдено разделов: {len(result)}"
            return text + (" · " + ", ".join(sources) if sources else "")
        return f"Получено записей: {len(result)}"

    if not isinstance(result, dict):
        return "Получен результат"

    code = result.get("code")
    parts = []
    order_id = result.get("order_id") or result.get("id")
    if order_id:
        parts.append(f"Заказ {order_id}")
    if code:
        parts.append(RESULT_NAMES.get(code, code))
    if result.get("amount") is not None:
        parts.append(f"{format_amount(result['amount'])} ₽")
    return " · ".join(parts) or "Получены данные"


def show_trace(trace):
    for event in trace:
        kind = event.get("type")
        if kind == "model":
            calls = event.get("tool_count", 0)
            st.markdown(f"**{event['step']}. Обращение к модели**")
            st.caption(
                f"Запросов инструментов: {calls}" if calls else "Получен ответ модели"
            )
        elif kind == "tool":
            name = TOOL_NAMES.get(event["tool"], event["tool"])
            st.markdown(f"↳ **{name}**")
            st.caption(tool_description(event))
        elif kind == "human_decision":
            st.markdown("**Решение оператора**")
            code = event.get("result", {}).get("code", "")
            st.caption(RESULT_NAMES.get(code, code))
        elif kind == "api_error":
            st.error("Ошибка подключения к модели")



def show_panel(ctx):
    with st.container(border=True):
        st.markdown("**Текущая сессия**")
        st.caption("Email покупателя")
        st.write(ctx.email or "Не указан")
        st.button(
            "Новая сессия",
            on_click=reset_session,
            use_container_width=True,
        )
        st.caption("Сбросит диалог и учебную базу.")

    stats = st.session_state.last_result
    trace = st.session_state.last_trace
    with st.container(border=True):
        st.markdown("**Последний запрос**")
        if stats is None:
            st.caption("Показатели появятся после первого сообщения.")
        else:
            if ctx.pending:
                st.warning("Ожидает подтверждения")
            elif stats["status"] == "api_error":
                st.error("Ошибка API")
            elif trace and trace[-1].get("type") == "human_decision":
                code = trace[-1].get("result", {}).get("code", "")
                st.caption(RESULT_NAMES.get(code, "Действие не выполнено"))
            elif stats["status"] == "step_limit":
                st.warning("Достигнут лимит шагов")

            st.write(f"Шаги: {stats['steps']} · Время: {stats['seconds']:.1f} с")
            if stats["status"] == "api_error":
                st.caption("Токены: неполные данные")
            else:
                tokens = stats["tokens"]
                st.caption(f"Токены: {format_amount(tokens) if tokens is not None else 'нет данных'}")

        if trace:
            with st.expander("Ход выполнения"):
                show_trace(trace)
            with st.expander("Технический лог"):
                st.json(trace)
                st.download_button(
                    "Скачать JSON",
                    data=json.dumps(trace, ensure_ascii=False, indent=2),
                    file_name="trace.json",
                    mime="application/json",
                    use_container_width=True,
                )


def show_chat(ctx):
    st.subheader("Диалог")
    example = None

    if not st.session_state.chat:
        with st.container(border=True):
            st.write("Здравствуйте! Чем помочь?")
            st.caption("Выберите пример или задайте свой вопрос.")
            for column, (label, question) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
                if column.button(label, use_container_width=True):
                    example = question

    for item in st.session_state.chat:
        role = item["role"]
        with st.chat_message(role, avatar=AVATARS[role]):
            st.write(item["content"])

    if ctx.pending:
        show_confirmation(ctx)
    return example


def main():
    st.set_page_config(
        page_title="Поддержка онлайн-курсов",
        page_icon="🎧",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    today = date.fromisoformat(TODAY).strftime("%d.%m.%Y")
    st.markdown(
        f"""
        <div class="support-header">
          <div>
            <div class="eyebrow">Учебный магазин</div>
            <div class="heading">Поддержка онлайн-курсов</div>
          </div>
          <div class="date">Дата в системе: {today}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "ctx" not in st.session_state:
        init_session()
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    ctx = st.session_state.ctx

    chat, panel = st.columns([2.2, 1], gap="large")
    with panel:
        show_panel(ctx)
    with chat:
        example = show_chat(ctx)

    task = st.chat_input(
        "Введите сообщение",
        disabled=ctx.pending is not None,
    ) or example

    if task:
        with chat:
            st.session_state.chat.append({"role": "user", "content": task})
            with st.chat_message("user", avatar=AVATARS["user"]):
                st.write(task)
            with st.spinner("Обрабатываю запрос…"):
                result = run_agent(task, ctx, LLMClient(), st.session_state.history)
        st.session_state.chat.append({"role": "assistant", "content": result.answer})
        st.session_state.last_trace = list(result.trace)
        st.session_state.last_result = {
            "steps": result.steps,
            "seconds": result.seconds,
            "tokens": result.tokens,
            "status": result.status,
        }
        st.rerun()


if __name__ == "__main__":
    main()
