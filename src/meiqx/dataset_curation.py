"""Streaming preparation of a licensed Python instruction dataset.

The importer is bounded, records provenance, and never executes code from the
dataset. It is an optional tool separate from the model trainer.
"""

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path


PUBLIC_DATASET_ID = "Nan-Do/instructional_code-search-net-python"
EXPECTED_LICENSE = "apache-2.0"
DATASET_CARD_URL = "https://huggingface.co/datasets/Nan-Do/instructional_code-search-net-python"
_MAX_OUTPUT_EXAMPLES = 100_000
_MAX_SCANNED_EXAMPLES = 1_000_000
_MAX_PROMPT_CHARS = 8_000
_MAX_COMPLETION_CHARS = 12_000

_CODE_CUE = re.compile(
    r"(?is)(\x60{3}|\x60(?:python|py)\x60|\bpython\b|\bcode\b|\bfunction\b|"
    r"\bprogram(?:ming)?\b|\balgorithm\b|\bimplement\b|"
    r"(?m:^\s*(?:async\s+def|def|class|from\s+\w+|import\s+\w+)\b))"
)
_UNSAFE_CUE = re.compile(
    r"(?i)\b(?:malware|ransomware|keylogger|spyware|credential theft|"
    r"steal passwords?|phishing kit|botnet|backdoor|remote access trojan|"
    r"exfiltrat(?:e|ion)|password stealer)\b"
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(?:api[_ -]?key|access[_ -]?token|secret[_ -]?key|password)\s*[:=]\s*['\"][^'\"]{8,}"
)


def _normalise_text(value):
    return " ".join(value.casefold().split())


def normalise_public_example(row, index, seen_prompts=None):
    """Return (example, rejection_reason); dataset code is never executed."""
    if not isinstance(row, dict):
        return None, "not_object"

    prompt = row.get("INSTRUCTION", row.get("instruction", row.get("prompt", "")))
    completion = row.get("RESPONSE", row.get("response", row.get("completion", "")))
    if not isinstance(prompt, str) or not isinstance(completion, str):
        return None, "missing_text"
    prompt = prompt.strip()
    completion = completion.strip()
    if len(prompt) < 20 or len(completion) < 20:
        return None, "too_short"
    if len(prompt) > _MAX_PROMPT_CHARS or len(completion) > _MAX_COMPLETION_CHARS:
        return None, "too_long"
    if not _CODE_CUE.search(prompt) and not _CODE_CUE.search(completion):
        return None, "not_code_related"
    combined = prompt + "\n" + completion
    if _UNSAFE_CUE.search(combined):
        return None, "unsafe_topic_filtered"
    if _SECRET_ASSIGNMENT.search(combined):
        return None, "possible_secret_filtered"

    prompt_key = _normalise_text(prompt)
    if seen_prompts is not None:
        if prompt_key in seen_prompts:
            return None, "duplicate_prompt"
        seen_prompts.add(prompt_key)

    raw_id = row.get("id", row.get("ID", row.get("source_id", index)))
    if not isinstance(raw_id, (str, int)):
        raw_id = index
    digest = hashlib.sha256((str(raw_id) + "\n" + prompt).encode("utf-8")).hexdigest()[:16]
    return {
        "id": f"nan-do-python-{index}-{digest}",
        "role": "coding",
        "prompt": prompt,
        "completion": completion,
    }, None


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_curation_limits(max_examples, max_scan):
    for name, value, upper in (
        ("max_examples", max_examples, _MAX_OUTPUT_EXAMPLES),
        ("max_scan", max_scan, _MAX_SCANNED_EXAMPLES),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0 or value > upper:
            raise ValueError(f"{name} must be an integer from 1 to {upper}")
    if max_scan < max_examples:
        raise ValueError("max_scan must be greater than or equal to max_examples")


def prepare_public_python_dataset(
    output_path,
    max_examples=20_000,
    max_scan=500_000,
    revision="main",
    seed=42,
    overwrite=False,
):
    """Stream a bounded, filtered subset and record exact dataset provenance."""
    validate_curation_limits(max_examples, max_scan)
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision must be a non-empty Hugging Face revision")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 or seed > 2**31 - 1:
        raise ValueError("seed must be an integer from 0 to 2147483647")
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be a boolean")

    destination = Path(output_path).expanduser().resolve()
    manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and (destination.exists() or manifest_path.exists()):
        raise ValueError(
            f"Output already exists: {destination}. Choose another path or pass --overwrite."
        )

    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Dataset preparation requires the optional datasets dependency. "
            "Install it with: pip install -e '.[training]'"
        ) from exc

    api = HfApi()
    info = api.dataset_info(PUBLIC_DATASET_ID, revision=revision.strip())
    card = getattr(info, "cardData", None)
    if hasattr(card, "to_dict"):
        card = card.to_dict()
    if not isinstance(card, dict):
        card = {}
    license_id = str(card.get("license", "")).strip().lower()
    if license_id != EXPECTED_LICENSE:
        raise RuntimeError(
            f"Expected dataset card license {EXPECTED_LICENSE!r}, received {license_id!r}. "
            "Review the dataset's current license before using it."
        )
    resolved_revision = getattr(info, "sha", None)
    if not isinstance(resolved_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", resolved_revision):
        raise RuntimeError("Could not resolve the dataset to a full immutable 40-character commit SHA")

    stream = load_dataset(
        PUBLIC_DATASET_ID,
        split="train",
        streaming=True,
        revision=resolved_revision,
    )
    stream = stream.shuffle(seed=seed, buffer_size=10_000)

    counts = Counter()
    seen_prompts = set()
    scanned = 0
    accepted = 0
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    manifest_tmp = None
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
            for index, row in enumerate(stream):
                if scanned >= max_scan or accepted >= max_examples:
                    break
                scanned += 1
                example, reason = normalise_public_example(row, index, seen_prompts)
                if example is None:
                    counts[reason] += 1
                    continue
                output.write(json.dumps(example, ensure_ascii=False) + "\n")
                accepted += 1

        if accepted < 2:
            raise RuntimeError(
                f"Only {accepted} usable examples found after scanning {scanned} rows; "
                "review filters or choose another dataset."
            )

        output_hash = _hash_file(temporary_path)
        manifest = {
            "schema_version": 1,
            "status": "prepared",
            "dataset_id": PUBLIC_DATASET_ID,
            "dataset_card_url": DATASET_CARD_URL,
            "dataset_license": license_id,
            "resolved_revision": resolved_revision,
            "requested_revision": revision.strip(),
            "seed": seed,
            "scan": {
                "rows_scanned": scanned,
                "examples_written": accepted,
                "max_examples": max_examples,
                "max_scan": max_scan,
                "rejected_by_reason": dict(sorted(counts.items())),
            },
            "output": {
                "path": str(destination),
                "sha256": output_hash,
                "size_bytes": temporary_path.stat().st_size,
            },
            "training_notes": [
                "The source combines code-generation and code-explanation tasks.",
                "Rows are filtered with simple text heuristics; this is not a semantic quality guarantee.",
                "The trainer will create a deterministic prompt-group train/validation split.",
                "Inspect a random sample and evaluate on an independent code benchmark before accepting the fine-tune.",
                "The source dataset card declares Apache-2.0; preserve attribution and review upstream source-code licensing before redistributing derived data.",
            ],
        }
        manifest_tmp = temporary_path.with_suffix(".manifest.tmp")
        manifest_tmp.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        if destination.exists() and not overwrite:
            raise ValueError(f"Output appeared during preparation: {destination}")
        if manifest_path.exists() and not overwrite:
            raise ValueError(f"Manifest appeared during preparation: {manifest_path}")
        os.replace(temporary_path, destination)
        os.replace(manifest_tmp, manifest_path)
        return manifest
    finally:
        temporary_path.unlink(missing_ok=True)
        if manifest_tmp is not None:
            manifest_tmp.unlink(missing_ok=True)
