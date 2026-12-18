"""Command-line interface for submitting and operating MEI-QX."""

import argparse
import json
import sys
from pathlib import Path

from .benchmark import load_suite, run_benchmark
from .catalog import model_catalog, recommend_models
from .diagnostics import doctor, model_profiles
from .orchestrator import Orchestrator, PipelineExecutionError
from .memory import available_memory_mb
from .scheduler import Scheduler


def _load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _parse_payload(value):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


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

    workflow = subparsers.add_parser(
        "workflow", help="run a configured multi-specialist workflow sequentially"
    )
    workflow.add_argument("--name", required=True)
    workflow.add_argument("--input", required=True)
    workflow.add_argument("--run-id")

    coordinate = subparsers.add_parser(
        "coordinate", help="let the coordinator model choose an allowed workflow"
    )
    coordinate.add_argument("--input", required=True)
    coordinate.add_argument("--run-id")

    pipeline_status = subparsers.add_parser(
        "pipeline-status", help="inspect a pipeline or list recent pipeline runs"
    )
    pipeline_status.add_argument("--run-id")
    pipeline_status.add_argument("--limit", type=int, default=10)

    context_plan = subparsers.add_parser(
        "context-plan", help="preview a memory-aware context recommendation without loading a model"
    )
    context_plan.add_argument("--model", required=True)
    context_plan.add_argument("--context-tokens", type=int)

    benchmark = subparsers.add_parser(
        "benchmark", help="benchmark one or more specialist models sequentially"
    )
    benchmark.add_argument(
        "--model", action="append", required=True,
        help="configured model ID; repeat to compare models in the supplied order",
    )
    benchmark.add_argument("--suite", help="JSON benchmark suite (defaults to quick smoke suite)")
    benchmark.add_argument("--iterations", type=int, default=1)
    benchmark.add_argument("--output", help="JSON report path")

    subparsers.add_parser("doctor", help="check model files, executables, context, and RAM")
    subparsers.add_parser("models", help="list configured model profiles")
    subparsers.add_parser("catalog", help="show the configured specialist model catalog")

    recommend = subparsers.add_parser(
        "recommend", help="find role-matching models that fit configured memory estimates"
    )
    recommend.add_argument("--role", required=True, help="specialist role, such as coding or research")
    recommend.add_argument("--context-tokens", type=int, help="context size to evaluate for every candidate")
    recommend.add_argument(
        "--available-memory-mb", type=int,
        help="override detected available RAM for a what-if device budget",
    )
    recommend.add_argument("--limit", type=int, default=10)
    recommend.add_argument(
        "--eligible-only", action="store_true",
        help="omit profiles that are not verified as memory-eligible",
    )
    recommend.add_argument(
        "--benchmark-aware", action="store_true",
        help="rank only using comparable persisted benchmark results when available",
    )
    recommend.add_argument("--minimum-benchmark-samples", type=int, default=3)
    recommend.add_argument("--benchmark-history-runs", type=int, default=5)
    subparsers.add_parser("workflows", help="list configured sequential workflows")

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
    if args.action == "catalog":
        models = model_catalog(config.get("models", {}))
        print(json.dumps({
            "model_count": len(models),
            "models": models,
            "note": "Configured metadata only; no model files are downloaded or loaded.",
        }, indent=2))
        return
    if args.action == "recommend":
        if args.limit <= 0:
            raise SystemExit("--limit must be a positive integer")
        if args.benchmark_aware:
            scheduler = Scheduler(config)
            try:
                report = scheduler.recommend_for_role(
                    role=args.role,
                    context_tokens=args.context_tokens,
                    benchmark_aware=True,
                    minimum_benchmark_samples=args.minimum_benchmark_samples,
                    benchmark_history_limit=args.benchmark_history_runs,
                    available_memory_override=args.available_memory_mb,
                )
            finally:
                scheduler.close()
        else:
            detected_memory = available_memory_mb()
            selected_memory = (
                args.available_memory_mb
                if args.available_memory_mb is not None
                else detected_memory
            )
            report = recommend_models(
                config.get("models", {}),
                role=args.role,
                available_memory_mb=selected_memory,
                context_tokens=args.context_tokens,
                fallback_min_free_mb=int(config.get("min_free_mb", 700)),
                limit=None,
                include_ineligible=not args.eligible_only,
            )
            report["memory_source"] = (
                "command_line_override"
                if args.available_memory_mb is not None
                else "host_and_cgroup_detection"
            )
        models = report["models"]
        if args.eligible_only:
            models = [
                item for item in models
                if item.get("eligible") and (
                    not args.benchmark_aware or item.get("runnable")
                )
            ]
        report["models"] = models[:args.limit]
        report["candidate_count"] = len(report["models"])
        report["eligible_count"] = sum(
            1 for item in report["models"] if item.get("eligible")
        )
        print(json.dumps(report, indent=2))
        return
    if args.action == "context-plan":
        scheduler = Scheduler(config)
        try:
            print(json.dumps(
                scheduler.context_plan(args.model, args.context_tokens),
                indent=2,
            ))
        finally:
            scheduler.close()
        return
    if args.action == "workflows":
        workflows = config.get("workflows", {})
        if not isinstance(workflows, dict):
            raise SystemExit("Configuration error: workflows must be an object")
        print(json.dumps([
            {
                "name": name,
                "description": definition.get("description", "")
                if isinstance(definition, dict)
                else "",
                "stages": [
                    {
                        "name": stage.get("name"),
                        "model": stage.get("model"),
                        "model_role": stage.get("model_role"),
                        "selection_policy": stage.get("selection_policy", "resource"),
                    }
                    for stage in definition.get("stages", [])
                    if isinstance(stage, dict)
                ] if isinstance(definition, dict) else [],
            }
            for name, definition in sorted(workflows.items())
        ], indent=2))
        return

    scheduler = Scheduler(config)
    try:
        if args.action == "benchmark":
            loaded = load_suite(args.suite)
            suite = {
                "name": loaded["name"],
                "version": loaded["version"],
                "description": loaded["description"],
                "cases": [
                    {
                        "id": case["id"],
                        "category": case["category"],
                        "input": case["input"],
                        "context_tokens": case["context_tokens"],
                        "checks": case["checks"],
                        "weight": case["weight"],
                    }
                    for case in loaded["cases"]
                ],
            }
            report = run_benchmark(
                scheduler,
                args.model,
                suite=suite,
                iterations=args.iterations,
                report_path=args.output,
            )
            print(json.dumps({
                "run_id": report["run_id"],
                "suite": report["suite"],
                "models": report["models"],
                "report_path": report["report_path"],
            }, indent=2))
        elif args.action == "submit":
            print(
                scheduler.submit(
                    args.model, json.loads(args.input), args.id, args.context_tokens
                )
            )
        elif args.action == "run":
            print(json.dumps({"processed": scheduler.run(args.max_tasks)}))
        elif args.action == "status":
            print(json.dumps(scheduler.store.summary(args.limit), indent=2))
        elif args.action == "pipeline-status":
            if args.run_id:
                detail = scheduler.store.pipeline_detail(args.run_id)
                if detail is None:
                    raise SystemExit(f"Unknown pipeline run: {args.run_id}")
                print(json.dumps(detail, indent=2))
            else:
                print(json.dumps(scheduler.store.recent_pipelines(args.limit), indent=2))
        elif args.action in ("workflow", "coordinate"):
            orchestrator = Orchestrator(scheduler)
            try:
                if args.action == "workflow":
                    result = orchestrator.run_workflow(
                        args.name, _parse_payload(args.input), args.run_id
                    )
                else:
                    result = orchestrator.coordinate(
                        _parse_payload(args.input), args.run_id
                    )
                print(json.dumps(result, indent=2, ensure_ascii=False))
            except PipelineExecutionError as exc:
                print(
                    json.dumps(
                        {
                            "status": "failed",
                            "run_id": exc.run_id,
                            "error": str(exc),
                        },
                        indent=2,
                    ),
                    file=sys.stderr,
                )
                raise SystemExit(2) from exc
    finally:
        scheduler.close()


if __name__ == "__main__":
    main()
