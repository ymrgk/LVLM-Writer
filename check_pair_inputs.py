"""Inspect the actual inference inputs locally without changing dataset files."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import hashlib

from PIL import ImageOps, ImageStat

from models.image_processing import prepare_image
from models.qwen import get_image_path


def find_pair(root, run_id, pair_id):
    run_root = (root / "outputs" / "experiments").resolve()
    run = (run_root / run_id).resolve()
    if not run.is_relative_to(run_root):
        raise ValueError("Invalid run ID")
    with (run / "predictions.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["pair_id"] == pair_id:
                return row
    raise ValueError(f"Pair not found: {pair_id}")


def inspect_image(image):
    gray = ImageOps.grayscale(image)
    histogram = gray.histogram()
    total = sum(histogram)
    return {
        "size": image.size,
        "gray_min_max": gray.getextrema(),
        "gray_stddev": round(ImageStat.Stat(gray).stddev[0], 2),
        "dark_pixels_percent": round(100 * sum(histogram[:128]) / total, 3),
        "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="zero_shot_web_20261229_175314_065043")
    parser.add_argument("--pair", default="I000308")
    parser.add_argument("--preview", action="store_true", help="Open the two prepared images on macOS")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    pair = find_pair(root, args.run, args.pair)

    images = []
    summaries = []
    for label, key in (("A", "image_1_path"), ("B", "image_2_path")):
        path = get_image_path(root, pair[key])
        image = prepare_image(path)
        summary = inspect_image(image)
        print(f"\nImage {label}: {pair[key]}")
        for key, value in summary.items():
            if key != "pixel_sha256":
                print(f"  {key}: {value}")
        summaries.append(summary)
        images.append(image)

    identical = (summaries[0]["size"] == summaries[1]["size"]
                 and summaries[0]["pixel_sha256"] == summaries[1]["pixel_sha256"])
    print("\nIdentical prepared images:", identical)
    print("Pixel statistics describe the images; they do not prove handwriting quality.")
    if args.preview:
        if sys.platform != "darwin":
            print("Preview is only enabled on macOS.")
            return
        with TemporaryDirectory(prefix="lvlm_pair_preview_") as folder:
            paths = [Path(folder) / f"Image_{label}.png" for label in ("A", "B")]
            for image, path in zip(images, paths):
                image.save(path)
            subprocess.run(["open", "-a", "Preview", *map(str, paths)], check=True)
            input("Inspect both prepared images in Preview, then press Enter here to delete the temporary previews. ")
    print("No original dataset files or experiment results were changed.")

if __name__ == "__main__":
    main()
