import argparse
import uuid

from site_agent.chat import build_service
from site_agent.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chat with the site agent. Omit the question for an interactive session."
    )
    parser.add_argument("question", nargs="?")
    parser.add_argument("--session", default=None, help="session id; reuse it to continue a stored conversation")
    args = parser.parse_args()

    settings = get_settings()
    service = build_service(settings)
    session = args.session or uuid.uuid4().hex

    def turn(q: str) -> None:
        r = service.ask(q, session)
        print(r.answer)
        print(f"\n[allowed={r.allowed} reason={r.reason!r} est_cost=${r.cost_usd:.5f} session={session}]")

    if args.question:
        turn(args.question)
        return
    print("Ask about Keegan (empty line to quit).")
    while True:
        try:
            q = input("> ").strip()
        except EOFError:  # Ctrl-D
            break
        if not q:
            break
        turn(q)
