"""CLI for merging and quantizing a trained MEI-QX LoRA adapter."""

import argparse
import json
import sys

from .export import export_dry_run_report, prepare_export


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="meiqx-export",
        description="Merge one trained LoRA adapter and export it as a llama.cpp GGUF model.",
    )
    subparsers = parser.add_subparsers(dest="action", required=True)
    validate = subparsers.add_parser("validate", help="validate adapter/tools and print export plan")
    validate.add_argument("--config", required=True)
    run = subparsers.add_parser("run", help="merge adapter, convert to GGUF, and quantize")
    run.add_argument("--config", required=True)
    run.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    try:
        prepared = prepare_export(args.config)
        if args.action == "validate" or args.dry_run:
            report = export_dry_run_report(prepared)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            free_ram = report["available_ram_gb"]
            if free_ram is not None and free_ram < report["minimum_free_ram_gb"]:
                return 2
            return 0

        from .export import run_adapter_export
        run_adapter_export(prepared)
        return 0
    except (OSError, ValueError, RuntimeError, TimeoutError, TypeError) as exc:
        print(f"meiqx-export: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
