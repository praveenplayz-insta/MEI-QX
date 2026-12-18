"""CLI for preparing a bounded, provenance-tracked Python coding dataset."""

import argparse
import json
import sys

from .dataset_curation import prepare_public_python_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="meiqx-dataset",
        description="Stream and curate a public Apache-2.0 Python instruction dataset.",
    )
    subparsers = parser.add_subparsers(dest="action", required=True)
    prepare = subparsers.add_parser(
        "prepare-python",
        help="prepare a filtered, revision-pinned subset for the coding specialist",
    )
    prepare.add_argument("--output", required=True, help="output JSONL path")
    prepare.add_argument("--max-examples", type=int, default=20_000)
    prepare.add_argument("--max-scan", type=int, default=500_000)
    prepare.add_argument("--revision", default="main", help="dataset branch, tag, or commit to resolve and pin")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    try:
        manifest = prepare_public_python_dataset(
            output_path=args.output,
            max_examples=args.max_examples,
            max_scan=args.max_scan,
            revision=args.revision,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        print(f"meiqx-dataset: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
