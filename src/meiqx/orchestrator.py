"""Strictly sequential multi-specialist workflows and LLM-assisted routing."""

import json
import uuid

from .locking import scheduler_lock


class PipelineExecutionError(RuntimeError):
    def __init__(self, run_id, message):
        super().__init__(message)
        self.run_id = run_id


class Orchestrator:
    """Run configured specialist stages under one global scheduler lock."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.config = scheduler.config
        self.store = scheduler.store
        self.workflows = self.config.get("workflows", {})
        if not isinstance(self.workflows, dict):
            raise ValueError("workflows must be an object keyed by workflow name")
        self.max_stages = int(self.config.get("max_workflow_stages", 16))
        self.max_output_bytes = int(
            self.config.get("max_pipeline_output_bytes", 2 * 1024 * 1024)
        )
        if not 1 <= self.max_stages <= 64:
            raise ValueError("max_workflow_stages must be between 1 and 64")
        if self.max_output_bytes <= 0:
            raise ValueError("max_pipeline_output_bytes must be positive")

    def _validate_workflow(self, workflow_name):
        if workflow_name not in self.workflows:
            raise ValueError(f"Unknown workflow: {workflow_name}")
        definition = self.workflows[workflow_name]
        stages = definition.get("stages") if isinstance(definition, dict) else None
        if not isinstance(stages, list) or not stages:
            raise ValueError(f"Workflow {workflow_name} must define a non-empty stages list")
        if len(stages) > self.max_stages:
            raise ValueError(
                f"Workflow has {len(stages)} stages; configured maximum is {self.max_stages}"
            )

        validated = []
        for index, stage in enumerate(stages):
            if not isinstance(stage, dict):
                raise ValueError(f"Workflow stage {index + 1} must be an object")
            has_fixed_model = "model" in stage
            has_model_role = "model_role" in stage
            if has_fixed_model == has_model_role:
                raise ValueError(
                    f"Workflow stage {index + 1} must define exactly one of model or model_role"
                )
            model = stage.get("model") if has_fixed_model else None
            model_role = stage.get("model_role") if has_model_role else None
            if has_fixed_model and (
                not isinstance(model, str) or model not in self.scheduler.models
            ):
                raise ValueError(
                    f"Workflow stage {index + 1} references unknown model: {model}"
                )
            if has_model_role and (
                not isinstance(model_role, str) or not model_role.strip()
            ):
                raise ValueError(
                    f"Workflow stage {index + 1} has an invalid model_role"
                )
            context_tokens = stage.get("context_tokens")
            if context_tokens is not None and (
                not isinstance(context_tokens, int)
                or isinstance(context_tokens, bool)
                or context_tokens <= 0
            ):
                raise ValueError(
                    f"Workflow stage {index + 1} context_tokens must be a positive integer"
                )
            selection_policy = stage.get("selection_policy", "resource")
            if selection_policy not in {
                "resource", "benchmark", "benchmark_or_resource"
            }:
                raise ValueError(
                    f"Workflow stage {index + 1} selection_policy must be resource, "
                    "benchmark, or benchmark_or_resource"
                )
            if has_fixed_model and selection_policy != "resource":
                raise ValueError(
                    f"Workflow stage {index + 1} benchmark selection requires model_role"
                )
            minimum_benchmark_samples = stage.get("minimum_benchmark_samples", 3)
            if (
                not isinstance(minimum_benchmark_samples, int)
                or isinstance(minimum_benchmark_samples, bool)
                or minimum_benchmark_samples <= 0
            ):
                raise ValueError(
                    f"Workflow stage {index + 1} minimum_benchmark_samples must be positive"
                )
            benchmark_history_limit = stage.get("benchmark_history_limit", 5)
            if (
                not isinstance(benchmark_history_limit, int)
                or isinstance(benchmark_history_limit, bool)
                or not 1 <= benchmark_history_limit <= 100
            ):
                raise ValueError(
                    f"Workflow stage {index + 1} benchmark_history_limit must be 1..100"
                )
            name = stage.get("name", f"stage-{index + 1}")
            system_prompt = stage.get(
                "system_prompt",
                f"You are the {name} specialist. Complete your assigned stage carefully.",
            )
            if not isinstance(name, str) or not name:
                raise ValueError(f"Workflow stage {index + 1} has an invalid name")
            if not isinstance(system_prompt, str) or not system_prompt:
                raise ValueError(f"Workflow stage {index + 1} has an invalid system_prompt")
            validated.append(
                {
                    "name": name,
                    "model": model,
                    "model_role": model_role,
                    "selection_policy": selection_policy,
                    "minimum_benchmark_samples": minimum_benchmark_samples,
                    "benchmark_history_limit": benchmark_history_limit,
                    "system_prompt": system_prompt,
                    "context_tokens": context_tokens,
                    "temperature": stage.get("temperature", 0.2),
                    "max_tokens": stage.get("max_tokens"),
                }
            )
        return validated

    def _stage_request(self, stage, original_input, previous_output):
        task_context = {
            "task": original_input,
            "previous_output": previous_output,
            "instruction": (
                "Use the previous specialist output as context. "
                "Improve, validate, or extend it according to your stage role."
                if previous_output is not None
                else "This is the first stage. Work directly on the user's task."
            ),
        }
        request = {
            "messages": [
                {"role": "system", "content": stage["system_prompt"]},
                {
                    "role": "user",
                    "content": json.dumps(task_context, ensure_ascii=False),
                },
            ],
            "temperature": stage["temperature"],
        }
        if stage["max_tokens"] is not None:
            request["max_tokens"] = stage["max_tokens"]
        return request

    def _execute_step(
        self, run_id, step_index, name, model, request, context_tokens=None,
        selection=None,
    ):
        step_id = f"{run_id}:{step_index:02d}"
        self.store.create_pipeline_step(
            step_id, run_id, step_index, name, model, request
        )
        task = {
            "id": step_id,
            "model": model,
            "payload": {
                "_meiqx_context_tokens": context_tokens,
                "_meiqx_user_payload": request,
            },
        }
        try:
            self.scheduler.last_execution_metrics = None
            result = self.scheduler._execute(task)
            metrics = self.scheduler.last_execution_metrics
            result_size = len(
                json.dumps(result, ensure_ascii=False).encode("utf-8")
            )
            if result_size > self.max_output_bytes:
                raise ValueError(
                    f"Stage output is {result_size} bytes; limit is "
                    f"{self.max_output_bytes} bytes"
                )
        except Exception as exc:
            failure_metrics = self.scheduler.last_execution_metrics
            if selection is not None:
                failure_metrics = dict(failure_metrics or {})
                failure_metrics["model_selection"] = selection
            self.store.set_pipeline_step(
                step_id,
                "failed",
                error=f"{type(exc).__name__}: {exc}",
                metrics=failure_metrics,
            )
            raise
        if selection is not None:
            metrics = dict(metrics or {})
            metrics["model_selection"] = selection
        self.store.set_pipeline_step(
            step_id, "completed", result=result, metrics=metrics
        )
        return result

    def _run_validated_stages(
        self, run_id, workflow_name, stages, original_input, start_index=0
    ):
        previous_output = None
        for offset, stage in enumerate(stages):
            request = self._stage_request(stage, original_input, previous_output)
            model = stage["model"]
            selection = None
            if stage["model_role"] is not None:
                selection = self.scheduler.select_model_for_role(
                    stage["model_role"],
                    stage["context_tokens"],
                    selection_policy=stage["selection_policy"],
                    minimum_benchmark_samples=stage["minimum_benchmark_samples"],
                    benchmark_history_limit=stage["benchmark_history_limit"],
                )
                model = selection["model"]
            result = self._execute_step(
                run_id,
                start_index + offset,
                stage["name"],
                model,
                request,
                stage["context_tokens"],
                selection=selection,
            )
            previous_output = result
        return previous_output

    def run_workflow(self, workflow_name, payload, run_id=None):
        stages = self._validate_workflow(workflow_name)
        run_id = run_id or str(uuid.uuid4())
        created = False
        try:
            with scheduler_lock(
                self.scheduler.lock_path,
                timeout=self.scheduler.lock_timeout_seconds,
            ):
                self.store.create_pipeline(run_id, workflow_name, payload)
                created = True
                result = self._run_validated_stages(
                    run_id, workflow_name, stages, payload
                )
                self.store.finish_pipeline(run_id, "completed", result=result)
                return {
                    "run_id": run_id,
                    "workflow": workflow_name,
                    "status": "completed",
                    "result": result,
                }
        except Exception as exc:
            if created:
                self.store.finish_pipeline(
                    run_id, "failed", error=f"{type(exc).__name__}: {exc}"
                )
            if isinstance(exc, PipelineExecutionError):
                raise
            raise PipelineExecutionError(
                run_id, f"Pipeline {run_id} failed: {type(exc).__name__}: {exc}"
            ) from exc

    def coordinate(self, payload, run_id=None):
        """Ask a configured router model to select only an allow-listed workflow."""
        coordinator = self.config.get("coordinator")
        if not isinstance(coordinator, dict):
            raise ValueError("coordinator configuration is required")
        router_model = coordinator.get("model")
        if not isinstance(router_model, str) or router_model not in self.scheduler.models:
            raise ValueError("coordinator.model must reference a configured model")

        allowed = coordinator.get("allowed_workflows", list(self.workflows))
        if (
            not isinstance(allowed, list)
            or not allowed
            or not all(isinstance(item, str) and item in self.workflows for item in allowed)
        ):
            raise ValueError("coordinator.allowed_workflows must contain known workflow names")
        for workflow_name in allowed:
            self._validate_workflow(workflow_name)

        system_prompt = coordinator.get(
            "system_prompt",
            "You are the MEI-QX task coordinator. Choose exactly one workflow from "
            "the supplied allow-list. Do not invent model names, tools, or workflows. "
            'Return only strict JSON: {"workflow":"allowed-name","task":"clear task"} .',
        )
        if not isinstance(system_prompt, str) or not system_prompt:
            raise ValueError("coordinator.system_prompt must be a non-empty string")
        router_max_tokens = coordinator.get("max_tokens", 256)
        if (
            not isinstance(router_max_tokens, int)
            or isinstance(router_max_tokens, bool)
            or router_max_tokens <= 0
        ):
            raise ValueError("coordinator.max_tokens must be a positive integer")

        run_id = run_id or str(uuid.uuid4())
        created = False
        try:
            with scheduler_lock(
                self.scheduler.lock_path,
                timeout=self.scheduler.lock_timeout_seconds,
            ):
                self.store.create_pipeline(run_id, "__coordinator__", payload)
                created = True
                routing_input = {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "request": payload,
                                    "allowed_workflows": [
                                        {
                                            "name": name,
                                            "description": (
                                                self.workflows[name].get("description", "")
                                                if isinstance(self.workflows[name], dict)
                                                else ""
                                            ),
                                        }
                                        for name in allowed
                                    ],
                                    "response_schema": {
                                        "workflow": "one exact allowed workflow name",
                                        "task": "string describing the user's task",
                                    },
                                },
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    "temperature": 0.0,
                    "max_tokens": router_max_tokens,
                }
                route_result = self._execute_step(
                    run_id,
                    0,
                    "coordinator-router",
                    router_model,
                    routing_input,
                    coordinator.get("context_tokens"),
                )
                route_text = (
                    route_result.get("text")
                    if isinstance(route_result, dict)
                    else route_result
                )
                if not isinstance(route_text, str):
                    raise ValueError("Coordinator must return JSON text")
                try:
                    route = json.loads(route_text.strip())
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "Coordinator output must be strict JSON with workflow and task"
                    ) from exc
                if not isinstance(route, dict):
                    raise ValueError("Coordinator output must be a JSON object")
                if set(route) != {"workflow", "task"}:
                    raise ValueError(
                        "Coordinator JSON must contain exactly workflow and task fields"
                    )
                selected = route["workflow"]
                routed_task = route["task"]
                if not isinstance(selected, str) or not selected:
                    raise ValueError("Coordinator workflow must be a non-empty string")
                if not isinstance(routed_task, str) or not routed_task.strip():
                    raise ValueError("Coordinator task must be a non-empty string")
                if selected not in allowed:
                    raise ValueError(
                        f"Coordinator selected disallowed workflow: {selected}"
                    )
                if not isinstance(
                    routed_task, (str, dict, list, int, float, bool)
                ) and routed_task is not None:
                    raise ValueError("Coordinator task must be JSON-serializable")
                # Reject NaN/Infinity and other non-JSON values before persistence.
                json.dumps(routed_task, allow_nan=False)
                stages = self._validate_workflow(selected)
                self.store.update_pipeline_workflow(run_id, selected)
                result = self._run_validated_stages(
                    run_id, selected, stages, routed_task, start_index=1
                )
                final = {
                    "run_id": run_id,
                    "workflow": selected,
                    "status": "completed",
                    "route": route,
                    "result": result,
                }
                self.store.finish_pipeline(run_id, "completed", result=final)
                return final
        except Exception as exc:
            if created:
                self.store.finish_pipeline(
                    run_id, "failed", error=f"{type(exc).__name__}: {exc}"
                )
            if isinstance(exc, PipelineExecutionError):
                raise
            raise PipelineExecutionError(
                run_id, f"Coordinated pipeline {run_id} failed: {type(exc).__name__}: {exc}"
            ) from exc
