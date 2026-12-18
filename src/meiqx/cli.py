"""Command-line interface for submitting and operating MEI-QX."""

import argparse
import json
from pathlib import Path

from .diagnostics import doctor, model_profiles
from .scheduler import Scheduler


def _load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(prog="meiqx")
    parser.add_argument("--config", default="meiqx.json")
    subparsers = parser.add_subparsers(dest="action", required=True)

    submit = subparsers.add_parser("submit", help="queue a task for one specialist")
    submit.add_argument("--model", required=True)
    submit.add_argument("--input", required=True)
    submit.add_argument("--id")
    submit.add_argument(
        "--context-tokens",
        type=int,
        help="requested context window; must not exceed the model maximum",
    )

    run = subparsers.add_parser("run", help="execute queued tasks sequentially")
    run.add_argument("--max-tasks", type=int)

    subparsers.add_parser("doctor", help="check model files, executables, context, and RAM")
    subparsers.add_parser("models", help="list configured model profiles")

    status = subparsers.add_parser("status", help="show queue counts and recent tasks")
    status.add_argument("--limit", type=int, default=10)

    args = parser.parse_args()
    config = _load_config(args.config)

    if args.action == "doctor":
        print(json.dumps(doctor(config), indent=2))
        return
    if args.action == "models":
        print(json.dumps(model_profiles(config), indent=2))
        return

    scheduler = Scheduler(config)
    try:
        if args.action == "submit":
            print(
                scheduler.submit(
                    args.model, json.loads(args.input), args.id, args.context_tokens
                )
            )
        elif args.action == "run":
            print(json.dumps({"processed": scheduler.run(args.max_tasks)}))
        elif args.action == "status":
            print(json.dumps(scheduler.store.summary(args.limit), indent=2))
    finally:
        scheduler.close()


if __name__ == "__main__":
    main()
