"""Curation for the dedicated MEI-QX code-review specialist dataset.

The source revision and file hash are recorded for reproducibility. Dataset
content is treated as data: this module never executes submitted code.
"""

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path


PUBLIC_DATASET_ID = "irfanalee/github-code-review-full"
DATASET_FILENAME = "processed/train_cleaned.jsonl"
EXPECTED_LICENSE = "apache-2.0"
DATASET_CARD_URL = f"https://huggingface.co/datasets/{PUBLIC_DATASET_ID}"
_MAX_EXAMPLES = 100_000
_MAX_SCAN = 1_000_000
_MAX_PROMPT_CHARS = 16_000
_MAX_COMPLETION_CHARS = 12_000

_REVIEW_CUE = re.compile(
    r"(?i)\b(review|reviewing|bug|bugs|issue|issues|pull request|diff|"
    r"code review|improve|improvement|refactor|feedback|suggestion|"
    r"quality|security|problem|function|class|commit)\b"
)
_SECRET_ASSIGNMENT = re.compile(
    r"""(?i)\b(?:api[_ -]?key|access[_ -]?token|secret[_ -]?key|password)\s*[:=]\s*['"][^'"]{8,}"""
)


def _normalise(value):
    return " ".join(value.casefold().split())


def _message_text(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = []
        for part in value:
            if isinstance(part, str) and part.strip():
                parts.append(part.strip())
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                if part["text"].strip():
                    parts.append(part["text"].strip())
        return "\n".join(parts)
    return ""


def normalise_reviewer_example(row, index, seen_prompts=None):
    """Return (reviewer example, rejection reason) without executing any code."""
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
        return None, "missing_messages"

    system_parts, user_parts, assistant_parts = [], [], []
    for message in row["messages"]:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "")).strip().lower()
        content = _message_text(message.get("content", ""))
        if not content:
            continue
        if role == "system":
            system_parts.append(content)
        elif role == "user":
            user_parts.append(content)
        elif role == "assistant":
            assistant_parts.append(content)

    if not user_parts or not assistant_parts:
        return None, "missing_user_or_assistant"

    prompt_parts = []
    if system_parts:
        prompt_parts.append("System instructions:\n" + "\n\n".join(system_parts))
    prompt_parts.append("\n\n".join(user_parts))
    prompt = "\n\n".join(prompt_parts).strip()
    completion = assistant_parts[-1].strip()

    if len(prompt) < 40 or len(completion) < 20:
        return None, "too_short"
    if len(prompt) > _MAX_PROMPT_CHARS or len(completion) > _MAX_COMPLETION_CHARS:
        return None, "too_long"
    user_request = "\n\n".join(user_parts)
    if not _REVIEW_CUE.search(user_request):
        return None, "not_review_related"
    if _SECRET_ASSIGNMENT.search(prompt + "\n" + completion):
        return None, "possible_secret_filtered"

    prompt_key = _normalise(prompt)
    if seen_prompts is not None:
        if prompt_key in seen_prompts:
            return None, "duplicate_prompt"
        seen_prompts.add(prompt_key)

    digest = hashlib.sha256((str(index) + "\n" + prompt).encode("utf-8")).hexdigest()[:16]
    return {
        "id": f"review-{digest}",
        "role": "reviewer",
        "prompt": prompt,
        "completion": completion,
    }, None


def _dataset_card_data(info):
    card = getattr(info, "cardData", None)
    if card is None:
        card = getattr(info, "card_data", None)
    if hasattr(card, "to_dict"):
        card = card.to_dict()
    return card if isinstance(card, dict) else {}


def prepare_reviewer_dataset(
    output_path,
    max_examples=1_000,
    max_scan=500_000,
    revision="main",
    overwrite=False,
):
    """Download, curate and pin the public reviewer dataset into UTF-8 JSONL."""
    for name, value, maximum in (
        ("max_examples", max_examples, _MAX_EXAMPLES),
        ("max_scan", max_scan, _MAX_SCAN),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0 or value > maximum:
            raise ValueError(f"{name} must be an integer from 1 to {maximum}")
    if max_scan < max_examples:
        raise ValueError("max_scan must be greater than or equal to max_examples")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision must be a non-empty dataset revision")
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")

    destination = Path(output_path).expanduser().resolve()
    manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and (destination.exists() or manifest_path.exists()):
        raise ValueError(f"Output already exists: {destination}. Choose another path or pass --overwrite.")

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Reviewer dataset preparation requires huggingface_hub. "
            "Install the training dependencies with: pip install -e '.[training-cpu]'"
        ) from exc

    api = HfApi()
    info = api.dataset_info(PUBLIC_DATASET_ID, revision=revision.strip())
    card = _dataset_card_data(info)
    license_id = str(card.get("license", "")).strip().lower()
    if license_id != EXPECTED_LICENSE:
        raise RuntimeError(
            f"Expected dataset card license {EXPECTED_LICENSE!r}, received {license_id!r}. "
            "Review the dataset's current license before training."
        )

    resolved_revision = getattr(info, "sha", None)
    if not isinstance(resolved_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", resolved_revision):
        raise RuntimeError("Could not resolve the dataset to a full immutable 40-character commit SHA.")

    source_file = hf_hub_download(
        repo_id=PUBLIC_DATASET_ID,
        filename=DATASET_FILENAME,
        repo_type="dataset",
        revision=resolved_revision,
    )
    raw_text = Path(source_file).read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError:
        payload = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    if isinstance(payload, dict):
        for key in ("data", "examples", "train"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected reviewer dataset format: expected a JSON list of message records.")

    examples = []
    rejected = Counter()
    seen_prompts = set()
    scanned = 0
    for index, row in enumerate(payload):
        if scanned >= max_scan or len(examples) >= max_examples:
            break
        scanned += 1
        example, reason = normalise_reviewer_example(row, index, seen_prompts)
        if example is None:
            rejected[reason] += 1
            continue
        examples.append(example)

    if len(examples) < 100:
        raise RuntimeError(
            f"Only {len(examples)} valid reviewer examples were curated from {scanned} rows; "
            "refusing to train on fewer than 100 examples."
        )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    manifest_temporary = temporary_path.with_suffix(".manifest.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as stream:
            for item in examples:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")

        digest = hashlib.sha256(temporary_path.read_bytes()).hexdigest()
        manifest = {
            "schema_version": 1,
            "status": "prepared",
            "dataset_id": PUBLIC_DATASET_ID,
            "dataset_card_url": DATASET_CARD_URL,
            "dataset_file": DATASET_FILENAME,
            "dataset_license": license_id,
            "requested_revision": revision.strip(),
            "resolved_revision": resolved_revision,
            "rows_scanned": scanned,
            "examples_written": len(examples),
            "rejected_by_reason": dict(sorted(rejected.items())),
            "output": {
                "path": str(destination),
                "sha256": digest,
                "size_bytes": temporary_path.stat().st_size,
            },
            "notes": [
                "The source dataset is a public code-review conversation corpus.",
                "Curation checks message structure, task cues, length, duplicate prompts and obvious secret assignments.",
                "These heuristics do not establish review correctness or semantic dataset quality.",
                "Review source repository licenses and preserve dataset attribution before redistributing derived data or adapters.",
            ],
        }
        manifest_temporary.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, destination)
        os.replace(manifest_temporary, manifest_path)
        return manifest
    finally:
        temporary_path.unlink(missing_ok=True)
        manifest_temporary.unlink(missing_ok=True)
