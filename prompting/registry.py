"""Prompt registry: stable IDs, versions, parsers and prompt fingerprints.

To add a new prompt, put its text in its technique module and register it here.
Do not reuse an ID for different text. Old web IDs remain valid as aliases.
"""
import hashlib
import re

from prompting.direct.zero_shot import (
    ZERO_SHOT_PROMPT, PROMPT_VERSION, BALANCED_ZERO_SHOT,
    DIFFERENCES_ZERO_SHOT, parse_zero_shot_response,
)
from prompting.cot.zero_shot import (
    COT_PROMPT, COT_PROMPT_VERSION, DETAILED_COT_PROMPT,
    DETAILED_COT_PROMPT_VERSION, BALANCED_COT_PROMPT,
    FORENSIC_STRUCTURED_COT_PROMPT,
    parse_cot_response, parse_detailed_cot_response,
)
from prompting.cot.fast_evidence import FAST_PROMPT_ID, FAST_EVIDENCE_PROMPT
from prompting.cot.contrastive_evidence import (
    CONTRAST_PROMPT_ID, CONTRASTIVE_EVIDENCE_PROMPT, parse_contrastive_response,
)

from prompting.cot.balanced_structural import (
    BALANCED_STRUCTURAL_ID, BALANCED_STRUCTURAL_PROMPT,
)

FAST_PROMPT_IDS = frozenset((
    FAST_PROMPT_ID, CONTRAST_PROMPT_ID, BALANCED_STRUCTURAL_ID,
))
from prompting.instruction.constraint_based import (
    CONSTRAINT_ZERO_SHOT,
)

# Stable prompt ID -> configuration. Only runnable techniques are exposed.
PROMPTS = {
    "DIR-ZS-001": {
        "name": "Standard Zero-shot", "technique": "Direct Zero-shot",
        "version": PROMPT_VERSION, "text": ZERO_SHOT_PROMPT,
        "parser": parse_zero_shot_response, "max_tokens": 32,
        "slug": "zero_shot",
    },
    "DIR-ZS-002": {
        "name": "Balanced Zero-shot", "technique": "Direct Zero-shot",
        "version": "1.0", "text": BALANCED_ZERO_SHOT,
        "parser": parse_zero_shot_response, "max_tokens": 32,
        "slug": "balanced_zero_shot",
    },
    "DIR-ZS-003": {
        "name": "Differences-focused Zero-shot", "technique": "Direct Zero-shot",
        "version": "1.0", "text": DIFFERENCES_ZERO_SHOT,
        "parser": parse_zero_shot_response, "max_tokens": 32,
        "slug": "differences_zero_shot",
    },
    "COT-ZS-001": {
        "name": "Zero-shot CoT", "technique": "Zero-shot CoT",
        "version": COT_PROMPT_VERSION, "text": COT_PROMPT,
        "parser": parse_cot_response, "max_tokens": 2048,
        "slug": "zero_shot_cot",
    },
    "COT-ZS-002": {
        "name": "Detailed Zero-shot CoT", "technique": "Zero-shot CoT",
        "version": DETAILED_COT_PROMPT_VERSION, "text": DETAILED_COT_PROMPT,
        "parser": parse_detailed_cot_response, "max_tokens": 2048,
        "slug": "zero_shot_detailed_cot",
    },
    "COT-ZS-003": {
        "name": "Balanced Zero-shot CoT", "technique": "Zero-shot CoT",
        "version": "1.0", "text": BALANCED_COT_PROMPT,
        "parser": parse_cot_response, "max_tokens": 2048,
        "slug": "balanced_zero_shot_cot",
    },
    "COT-ZS-004": {
        "name": "Forensic Structured Comparison", "technique": "Zero-shot CoT",
        "version": "1.0", "text": FORENSIC_STRUCTURED_COT_PROMPT,
        "parser": parse_cot_response, "max_tokens": 2048,
        "slug": "forensic_structured_cot",
    },
    FAST_PROMPT_ID: {
        "name": "Fast Evidence Comparison", "technique": "Zero-shot CoT",
        "version": "1.0", "text": FAST_EVIDENCE_PROMPT,
        "parser": parse_cot_response, "max_tokens": 192,
        "slug": "fast_evidence_cot",
    },
    CONTRAST_PROMPT_ID: {
        "name": "Contrastive Evidence Comparison", "technique": "Zero-shot CoT",
        "version": "1.0", "text": CONTRASTIVE_EVIDENCE_PROMPT,
        "parser": parse_contrastive_response, "max_tokens": 224,
        "slug": "contrastive_evidence_cot",
    },
    BALANCED_STRUCTURAL_ID: {
        "name": "Balanced Structural Comparison", "technique": "Zero-shot CoT",
        "version": "1.0", "text": BALANCED_STRUCTURAL_PROMPT,
        "parser": parse_contrastive_response, "max_tokens": 224,
        "slug": "balanced_structural_cot",
    },
    "INS-CON-001": {
        "name": "Constraint-based Zero-shot", "technique": "Constraint-based",
        "version": "1.0", "text": CONSTRAINT_ZERO_SHOT,
        "parser": parse_zero_shot_response, "max_tokens": 32,
        "slug": "constraint_based_zero_shot",
    },
}

# Existing experiment form values must keep resolving correctly.
LEGACY_IDS = {
    "zero_shot": "DIR-ZS-001",
    "zero_shot_cot": "COT-ZS-001",
    "zero_shot_detailed_cot": "COT-ZS-002",
}


def resolve_prompt_id(choice):
    prompt_id = LEGACY_IDS.get(choice, choice)
    if prompt_id not in PROMPTS:
        raise ValueError("Unsupported prompt ID")
    return prompt_id


def get_prompt(choice):
    return PROMPTS[resolve_prompt_id(choice)]


def prompt_metadata(choice):
    key = resolve_prompt_id(choice)
    spec = PROMPTS[key]
    return {
        "prompt_id": key,
        "prompt_name": spec["slug"],
        "prompt_label": spec["name"],
        "prompt_technique": spec["technique"],
        "prompt_version": spec["version"],
        "prompt_sha256": hashlib.sha256(spec["text"].encode("utf-8")).hexdigest(),
    }


def get_prompt_options():
    return {key: key + " - " + spec["name"] for key, spec in PROMPTS.items()}


def get_prompt_groups():
    groups = {}
    for key, spec in PROMPTS.items():
        group = spec["technique"]
        groups.setdefault(group, {})[key] = key + " - " + spec["name"]
    return groups


# Fixed hashes protect old IDs from silently changing their meaning.
# To change a prompt, create a NEW ID with its own hash.
FROZEN_HASHES = {
    'DIR-ZS-001': 'c9a3867221ff41588d09f078eeca6f7df44c9797efc228ea0fadf8f798dbde49',
    'DIR-ZS-002': '643aadcbf8fa2d7cdd43075a4f02deafaae3b8156645afaa3b6639fa995f4575',
    'DIR-ZS-003': '3fa846411f14172c067c70d0f00d910a60a3a54fa0f52d32e47ae643a0d8467b',
    'COT-ZS-001': '411952fa45e9de8957ee0c57c48ae32051bbaca75a7445b682681f2a720e8db7',
    'COT-ZS-002': 'f75bceef313562cdb0106ae9cf6ce3c54bb1bbad87fe3e933a05746aa9aa8da0',
    'COT-ZS-003': '3f69f025b85c9da1c6b1c8af41dcf8b0e8e149e2f84872d35ba5152b44a27c29',
    'COT-ZS-004': 'b5f4477016f9571d5fc9af8312fc9cf25ad023eb2742f5966ff098957ef9625d',
    'COT-ZS-005': 'c7780d46c3916e95c152919906f6368b84b425d43a26d7b7f4662a50a87c41b3',
    'COT-ZS-006': '1e1e844892cb35db3ee9c32c7a22bb5780bbb0ee5637f0ed2aeda05a5d6cd519',
    'COT-ZS-007': 'db808e02fdb95387dafb719d69b7cf9f9384bb3f541550b357f950fb7e07a219',
    'INS-CON-001': '965a1a045ef4dbaa84ff10f8bd40cadbc1cdbbb6445576fddff6565b9a1243c1',
}


def validate_registry():
    seen_text = set()
    for key, spec in PROMPTS.items():
        if not re.fullmatch(r"[A-Z]+(?:-[A-Z]+)*-[0-9]{3}", key):
            raise ValueError("Invalid prompt ID: " + key)
        if not spec["text"].strip() or not callable(spec["parser"]):
            raise ValueError("Invalid prompt configuration: " + key)
        if spec["text"] in seen_text:
            raise ValueError("Duplicate prompt text: " + key)
        if hashlib.sha256(spec["text"].encode("utf-8")).hexdigest() != FROZEN_HASHES.get(key):
            raise ValueError("Prompt text changed without a new ID: " + key)
        seen_text.add(spec["text"])

validate_registry()


def export_prompt_catalog(output_folder):
    """Export all active prompt definitions. Does not run models."""
    import csv
    from pathlib import Path
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    target = output_folder / "prompt_catalog.csv"
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Prompt ID", "Technique", "Prompt Name", "Version", "SHA-256"])
        for prompt_id in PROMPTS:
            meta = prompt_metadata(prompt_id)
            writer.writerow([prompt_id, meta["prompt_technique"],
                             meta["prompt_label"], meta["prompt_version"],
                             meta["prompt_sha256"]])
    return target


def export_prompt_history(project_folder):
    """List saved experiments with their recorded IDs and actual metrics.

    Older runs have no ID and are left as 'Not recorded (legacy run)'.
    No scores or results are invented.
    """
    import csv
    from pathlib import Path
    project_folder = Path(project_folder)
    output_folder = project_folder / "outputs"
    experiments = output_folder / "experiments"
    dest = output_folder / "prompt_experiment_history.csv"
    columns = ["Run ID", "Model", "Prompt ID", "Technique",
               "Prompt Name", "Prompt Version", "Pair Set ID", "Status",
               "Evaluated Pairs", "Accuracy", "FAR", "FRR", "EER", "Coverage"]

    def read_metrics(path):
        if not path.is_file():
            return {}
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = csv.DictReader(handle)
            return {row["metric"]: row["value"] for row in rows
                    if row.get("metric")}

    with dest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        if experiments.is_dir():
            for run in sorted(experiments.iterdir()):
                if not run.is_dir():
                    continue
                summary = read_metrics(run / "summary.csv")
                if not summary:
                    continue
                metrics = read_metrics(run / "metrics.csv")
                writer.writerow([
                    summary.get("run_id", run.name), summary.get("model_id", ""),
                    summary.get("prompt_id", "Not recorded (legacy run)"),
                    summary.get("prompt_technique", ""),
                    summary.get("prompt_name", ""), summary.get("prompt_version", ""),
                    summary.get("pair_set_id", ""), summary.get("run_status", ""),
                    metrics.get("evaluated_pairs", ""), metrics.get("accuracy", ""),
                    metrics.get("far", ""), metrics.get("frr", ""),
                    metrics.get("eer", ""), metrics.get("coverage", ""),
                ])
    export_prompt_catalog(output_folder)
    return dest
