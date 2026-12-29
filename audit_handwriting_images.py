"""Audit included handwriting images. Never modify Database or old pair sets."""
import csv
from datetime import datetime
from pathlib import Path
from collections import Counter

from models.image_processing import read_rgb, color_ranges, is_uniform_image
from models.qwen import get_image_path


def audit(project):
    project = Path(project).resolve()
    output = project / "outputs"
    manifest = output / "dataset_samples.csv"
    dest = output / (
        "handwriting_image_quality_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv"
    )
    counts = Counter()
    with manifest.open(encoding="utf-8-sig", newline="") as source, dest.open(
        "w", encoding="utf-8-sig", newline=""
    ) as target:
        writer = csv.writer(target)
        writer.writerow(["sample_id", "image_path", "width", "height", "max_rgb_range", "quality_flag"])
        for row in csv.DictReader(source):
            if row["sample_type"] != "handwriting" or row["status"] != "included":
                continue
            path = row["image_path"]
            width = height = contrast = ""
            try:
                image = read_rgb(get_image_path(project, path))
                width, height = image.size
                contrast = max(color_ranges(image))
                if is_uniform_image(image):
                    flag = "near_uniform_image"
                elif contrast <= 20:
                    flag = "low_contrast_review"
                else:
                    flag = "not_flagged"
            except (OSError, ValueError):
                flag = "unreadable_image"
            counts[flag] += 1
            writer.writerow([row["sample_id"], path, width, height, contrast, flag])
            if flag != "not_flagged":
                print(f"{flag}: {path}", flush=True)

    print("\nAudit summary:")
    for key in ("near_uniform_image", "low_contrast_review", "unreadable_image", "not_flagged"):
        print(f"{key}: {counts[key]}")
    print("Total:", sum(counts.values()))
    print("Report:", dest)
    print("Not flagged does not prove that handwriting is present.")
    print("No original images, dataset metadata or experiment results were changed.")
    return dest, counts


if __name__ == "__main__":
    audit(Path(__file__).resolve().parent)
