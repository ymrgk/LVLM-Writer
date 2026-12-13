import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

from api import LVLMConnector
from pair_generation import DATASET_PATH, OUTPUT_PATH


EXPECTED = {"1": "Same writer", "0": "Different writers"}
SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def select_pilot_pairs(csv_path, dataset_path):
    selected = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            label = row["ground_truth"]
            if label not in EXPECTED or label in selected:
                continue
            image_a = dataset_path / row["image1"]
            image_b = dataset_path / row["image2"]
            if all(
                image.is_file() and image.suffix.lower() in SUPPORTED_SUFFIXES
                for image in (image_a, image_b)
            ):
                selected[label] = (row["pair_id"], image_a, image_b)
            if len(selected) == len(EXPECTED):
                return selected
    raise ValueError(
        "Could not find one genuine and one impostor pair with existing "
        "PNG, JPEG, or WebP images. Check --dataset and pairs.csv."
    )


def main():
    parser = argparse.ArgumentParser(description="Run a two-pair LVLM-Writer pilot.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--pairs", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--model", help="Exact LM Studio model ID")
    parser.add_argument("--base-url", default="http://localhost:1234/v1")
    args = parser.parse_args()

    try:
        pairs = select_pilot_pairs(args.pairs, args.dataset)
        connector = LVLMConnector(args.base_url, args.model)
        output_dir = Path(__file__).resolve().parent / "results"
        output_dir.mkdir(exist_ok=True)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        completed = True

        for label, (pair_id, image_a, image_b) in pairs.items():
            record = connector.verify(image_a, image_b)
            decision = record.get("result", {}).get("decision")
            expected = EXPECTED[label]
            record.update(pair_id=pair_id, ground_truth=expected)
            if decision in EXPECTED.values():
                record["correct"] = decision == expected
            else:
                record["correct"] = None
                completed = False

            output = output_dir / f"pilot_{run_id}_pair_{pair_id}.json"
            output.write_text(json.dumps(record, ensure_ascii=False, indent=2),
                              encoding="utf-8")
            outcome = decision or f"Invalid output: {record.get('format_error', '')}"
            print(f"Pair {pair_id} | Expected: {expected} | Model: {outcome}")
            print(f"Saved: {output}")
        return 0 if completed else 2
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Pilot error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
