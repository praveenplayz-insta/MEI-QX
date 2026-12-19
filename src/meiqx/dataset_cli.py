"""CLI for preparing bounded, provenance-tracked specialist datasets."""

import argparse
import json
import sys

from .dataset_curation import prepare_public_python_dataset
from .reviewer_curation import prepare_reviewer_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="meiqx-dataset",
        description="Prepare revision-pinned public datasets for MEI-QX specialists.",
    )
    subparsers = parser.add_subparsers(dest="action", required=True)

    prepare_python = subparsers.add_parser(
        "prepare-python",
        help="prepare a filtered, revision-pinned Python coding dataset",
    )
    prepare_python.add_argument("--output", required=True, help="output JSONL path")
    prepare_python.add_argument("--max-examples", type=int, default=20_000)
    prepare_python.add_argument("--max-scan", type=int, default=500_000)
    prepare_python.add_argument("--revision", default="main", help="dataset branch, tag, or commit to resolve and pin")
    prepare_python.add_argument("--seed", type=int, default=42)
    prepare_python.add_argument("--overwrite", action="store_true")

    prepare_reviewer = subparsers.add_parser(
        "prepare-reviewer",
        help="prepare a filtered, revision-pinned code-review conversation dataset",
    )
    prepare_reviewer.add_argument("--output", required=True, help="output JSONL path")
    prepare_reviewer.add_argument("--max-examples", type=int, default=1_000)
    prepare_reviewer.add_argument("--max-scan", type=int, default=500_000)
    prepare_reviewer.add_argument("--revision", default="main", help="dataset branch, tag, or commit to resolve and pin")
    prepare_reviewer.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.action == "prepare-python":
            manifest = prepare_public_python_dataset(
                output_path=args.output,
                max_examples=args.max_examples,
                max_scan=args.max_scan,
                revision=args.revision,
                seed=args.seed,
                overwrite=args.overwrite,
            )
        else:
            manifest = prepare_reviewer_dataset(
                output_path=args.output,
                max_examples=args.max_examples,
                max_scan=args.max_scan,
                revision=args.revision,
                overwrite=args.overwrite,
            )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        print(f"meiqx-dataset: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
