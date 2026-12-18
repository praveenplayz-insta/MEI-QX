"""CLI for MEI-QX specialist training preflight and QLoRA runs."""

import argparse
import json
import sys

from .training import dry_run_report, prepare_training_run


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="meiqx-train",
        description="Validate datasets and fine-tune one specialist at a time with CPU LoRA or CUDA 4-bit QLoRA.",
    )
    subparsers = parser.add_subparsers(dest="action", required=True)

    validate = subparsers.add_parser(
        "validate", help="validate the JSONL dataset and print a training preflight without loading a model"
    )
    validate.add_argument("--config", required=True)

    run = subparsers.add_parser("run", help="run one CPU LoRA or CUDA QLoRA training job as selected in the config")
    run.add_argument("--config", required=True)
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and print the plan without importing PyTorch or downloading a model",
    )

    args = parser.parse_args(argv)
    try:
        prepared = prepare_training_run(args.config)
        if args.action == "validate" or args.dry_run:
            print(json.dumps(dry_run_report(prepared), indent=2, ensure_ascii=False))
            return 0

        from .qlora import run_qlora_training
        run_qlora_training(prepared)
        return 0
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        print(f"meiqx-train: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
