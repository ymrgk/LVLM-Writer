import argparse
import csv
from collections import Counter
from datetime import datetime
import hashlib
import http.client
import json
from pathlib import Path
import random
import secrets
import time

from prompts import PROMPTS

from pilot_connector import (
    MODEL,
    TEMPERATURE,
    MAX_TOKENS,
    api,
    image_payload,
    infer,
    parse
)

from pilot_metrics import metrics


# Load and validate the original pair dataset
def load_pairs(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    seen = set()
    ids = set()

    for row in rows:

        pid = int(row["pair_id"])

        a = row["image1"]
        b = row["image2"]

        truth = int(row["ground_truth"])

        w1 = row["writer1"]
        w2 = row["writer2"]

        key = frozenset((a, b))

        if pid in ids or a == b or key in seen:

            raise ValueError(
                f"Duplicate pair or ID: {pid}"
            )

        if (
            Path(a).parts[0] != w1
            or Path(b).parts[0] != w2
            or truth != int(w1 == w2)
        ):

            raise ValueError(
                f"Inconsistent writer or ground truth: {pid}"
            )

        expected_type = (
            "Genuine" if truth else "Impostor"
        )

        if row["pair_type"] != expected_type:

            raise ValueError(
                f"Inconsistent pair type: {pid}"
            )

        row["pair_id"] = pid
        row["ground_truth"] = truth

        seen.add(key)
        ids.add(pid)

    counts = Counter(
        row["ground_truth"] for row in rows
    )

    if counts != Counter({1: 402, 0: 402}):

        raise ValueError(
            "Expected original balanced 804-pair CSV"
        )

    return sorted(
        rows,
        key=lambda row: row["pair_id"]
    )


# Select equal numbers of genuine and impostor pairs
def select_pairs(rows, seed, n=20):

    if n < 2 or n > len(rows) or n % 2:

        raise ValueError(
            "Pair count must be even and within "
            "the available pair count"
        )

    rng = random.Random(seed)

    selected = []

    for truth in (1, 0):

        group = [
            row for row in rows
            if row["ground_truth"] == truth
        ]

        selected.extend(
            rng.sample(group, n // 2)
        )

    rng.shuffle(selected)

    return selected


# Save complete experiment results
def save_json(path, obj):

    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


# Run experiment
def run(args):

    db = args.dataset.resolve()
    csv_path = args.csv.resolve()

    seed = (
        args.seed
        if args.seed is not None
        else secrets.randbits(63)
    )

    rows = load_pairs(csv_path)

    selected = select_pairs(
        rows,
        seed,
        args.pairs
    )

    available_models = api("models")["data"]

    if not any(
        item.get("id") == args.model
        for item in available_models
    ):

        raise ValueError(
            "Load the requested model in LM Studio: "
            + args.model
        )

    out = (csv_path.parent / "results").resolve()

    if out.is_relative_to(db):

        raise ValueError(
            "Results must not be stored in dataset"
        )

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = datetime.now().strftime(
        "all_results_%Y%m%d_%H%M%S_%f.json"
    )

    report_path = out / filename

    # Store experiment settings
    report = {
        "model": args.model,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,

        "structured_output": False,
        "response_format": None,

        "seed": seed,
        "prompt_name": args.prompt,
        "prompt": PROMPTS[args.prompt],

        "csv_sha256": hashlib.sha256(
            csv_path.read_bytes()
        ).hexdigest(),

        "selected_pair_ids": [
            row["pair_id"] for row in selected
        ],

        "total_selected": len(selected),
        "completed": 0,
        "run_status": "RUNNING",

        "image_order": "CSV order",

        "metrics_policy": (
            "Uncertain and failed excluded from binary "
            "metrics; coverage and all-attempt accuracy reported."
        ),

        "metrics": metrics([]),
        "answers": []
    }

    # Save after every pair
    def checkpoint():

        temp = report_path.with_suffix(".tmp")

        save_json(temp, report)

        temp.replace(report_path)

    checkpoint()

    print(
        f"Seed: {seed} | "
        f"{len(selected)} pairs | "
        f"Results: {report_path}",
        flush=True
    )

    images = {}
    failures = {}

    try:

        # Prepare images
        for row in selected:

            for name in (
                row["image1"],
                row["image2"]
            ):

                if name in images or name in failures:
                    continue

                try:

                    images[name] = image_payload(
                        db, name
                    )

                except (OSError, ValueError) as e:

                    failures[name] = str(e)

        # Evaluate each selected pair
        for i, row in enumerate(selected, 1):

            pid = row["pair_id"]

            names = (
                row["image1"],
                row["image2"]
            )

            truth = row["ground_truth"]

            start = time.monotonic()

            record = {
                "pair_id": pid,
                "images": list(names),
                "ground_truth": truth,

                "expected": (
                    "Same writer"
                    if truth
                    else "Different writers"
                ),

                "raw_output": None,
                "parsed": None
            }

            pred = None
            answer = None

            try:

                if any(
                    name in failures
                    for name in names
                ):

                    raise ValueError(
                        "Image failure: "
                        + str([
                            failures[name]
                            for name in names
                            if name in failures
                        ])
                    )

                (ha, a), (hb, b) = [
                    images[name]
                    for name in names
                ]

                record["input_sha256"] = [
                    ha, hb
                ]

                # Reject identical images
                if ha == hb:

                    raise ValueError(
                        "Identical image pixels"
                    )

                # Only send images and prompt
                raw, finish = infer(
                    args.model,
                    a,
                    b,
                    PROMPTS[args.prompt]
                )

                record["raw_output"] = raw
                record["finish_reason"] = finish

                if finish == "length":

                    raise ValueError(
                        "Truncated response"
                    )

                answer = parse(raw)

                decision = answer["decision"]

                pred = {
                    "Same writer": 1,
                    "Different writers": 0,
                    "Uncertain": None
                }[decision]

                record["parsed"] = answer

            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                RuntimeError,
                http.client.HTTPException
            ) as e:

                record["error"] = str(e)

            # Determine result status
            if (
                answer
                and answer["decision"] == "Uncertain"
            ):

                status = "UNCERTAIN"

            elif pred is None:

                status = "FAILED"

            elif pred == truth:

                status = "CORRECT"

            else:

                status = "WRONG"

            record["predicted_decision"] = pred

            record["decision"] = (
                answer["decision"]
                if answer
                else None
            )

            record["status"] = status

            record["seconds"] = round(
                time.monotonic() - start,
                3
            )

            report["answers"].append(record)

            report["completed"] = len(
                report["answers"]
            )

            report["metrics"] = metrics(
                report["answers"]
            )

            checkpoint()

            print(
                f"[{i}/{len(selected)}] "
                f"Pair {pid} | "
                f"expected {record['expected']} | "
                f"predicted {record['decision']} | "
                f"{status}",
                flush=True
            )

            if status == "FAILED":

                print(
                    "    Error:",
                    record.get("error", "Unknown error"),
                    flush=True
                )

        report["run_status"] = "COMPLETED"

    except KeyboardInterrupt:

        report["run_status"] = "CANCELLED"

    except Exception:

        report["run_status"] = "STOPPED"
        raise

    finally:

        checkpoint()

    # Print final metrics
    m = report["metrics"]

    print({
        key: (
            f"{m[key] * 100:.2f}%"
            if m[key] is not None
            else "N/A"
        )
        for key in (
            "accuracy",
            "FAR",
            "FRR",
            "coverage",
            "accuracy_all_attempts"
        )
    }, flush=True)

    print(
        "All answers and metrics:",
        report_path
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="LVLM-Writer prompt experiments"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=(
            Path.home()
            / "OneDrive"
            / "Masaüstü"
            / "Database"
        )
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=(
            Path(__file__).resolve().parent
            / "pairs.csv"
        )
    )

    parser.add_argument(
        "--model",
        default=MODEL
    )

    parser.add_argument(
        "--seed",
        type=int
    )

    parser.add_argument(
        "--pairs",
        type=int,
        default=20
    )

    parser.add_argument(
        "--prompt",
        choices=list(PROMPTS),
        default="main"
    )

    args = parser.parse_args()

    try:

        run(args)

    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        KeyError,
        http.client.HTTPException
    ) as e:

        parser.exit(
            1,
            f"Test stopped: {e}\n"
        )