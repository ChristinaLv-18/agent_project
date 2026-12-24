"""Консольный чат агента, подтверждение выполняется человеком вне LLM."""
import argparse
import json
from agent.db import open_shop
from agent.loop import run_agent
from agent.llm import LLMClient
from agent.tools import ToolContext


def confirm(action):
    print(f"\nОператор: {action['tool']} {action['order_id']} "
          f"(сумма заказа {action['amount']} ₽).")
    return input("Подтвердить действие? [y/N]: ").strip().lower() in {"y", "yes", "д", "да"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="shop.db")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    conn = open_shop(args.db)
    ctx = ToolContext(conn, confirm=confirm)
    history = []
    client = LLMClient()
    print("Course Support AI Agent. /new — новая сессия; /exit — выход.")
    try:
        while True:
            task = input("\nПокупатель: ").strip()
            if task == "/exit":
                break
            if task == "/new":
                ctx = ToolContext(conn, confirm=confirm)
                history.clear()
                print("Новая сессия.")
                continue
            if not task:
                continue
            result = run_agent(task, ctx, client, history, max_steps=args.max_steps)
            print("Агент:", result.answer)
            print(f"[{result.steps} шагов; {result.tokens} токенов; {result.seconds:.2f} с]")
            if args.trace:
                print(json.dumps(result.trace, ensure_ascii=False, indent=2))
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        conn.close()


if __name__ == "__main__":
    main()
