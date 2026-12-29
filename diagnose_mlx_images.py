"""Check whether Qwen sees two distinct images and their order.

Run: python diagnose_mlx_images.py
Uses generated test images only. No experiments or dataset files are changed.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import sys
import time

from PIL import Image, ImageDraw

from models.image_processing import prepare_image
from models.qwen import QwenWriterVerifier, find_local_model


def make_controls(folder):
    square = Image.new("RGB", (448, 448), "white")
    ImageDraw.Draw(square).rectangle((95, 95, 353, 353), fill="red")
    circle = Image.new("RGB", (448, 448), "white")
    ImageDraw.Draw(circle).ellipse((95, 95, 353, 353), fill="blue")
    a, b = folder / "square.png", folder / "circle.png"
    square.save(a)
    circle.save(b)
    return a, b


def check_response(response, first, second):
    text = response.strip().upper()
    return bool(
        re.search(r"^\s*(?:IMAGE\s+)?A\s*:\s*" + first + r"\s*\.?\s*$", text, re.M)
        and re.search(r"^\s*(?:IMAGE\s+)?B\s*:\s*" + second + r"\s*\.?\s*$", text, re.M)
    )


def main():
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    folder = find_local_model()
    if folder is None:
        print("Local Qwen3-VL model not found.")
        return 1

    verifier = QwenWriterVerifier(folder)
    verifier.load_model()

    prompt = (
        "Describe each image independently. Identify the color and shape "
        "in the first image A and the second image B. "
        "Return exactly two lines:\nA: color shape\nB: color shape"
    )
    formatted = apply_chat_template(
        verifier.processor, verifier.config, prompt, num_images=2
    )
    all_passed = True
    with TemporaryDirectory(prefix="lvlm_vision_test_") as folder:
        square, circle = make_controls(Path(folder))
        for index, (first, second, expected_first, expected_second) in enumerate(
            (
                (square, circle, "RED SQUARE", "BLUE CIRCLE"),
                (circle, square, "BLUE CIRCLE", "RED SQUARE"),
            ), 1
        ):
            images = [prepare_image(first), prepare_image(second)]
            start = time.perf_counter()
            output = generate(
                verifier.model, verifier.processor, formatted, images,
                max_tokens=64, temperature=0.0, repetition_penalty=1.1,
                repetition_context_size=128, verbose=False,
            )
            response = output.text if hasattr(output, "text") else str(output)
            passed = check_response(response, expected_first, expected_second)
            all_passed = all_passed and passed
            print(f"\nTEST {index}: {time.perf_counter() - start:.2f} s")
            print(f"Expected: A: {expected_first}; B: {expected_second}")
            print(f"Model response:\n{response}")
            print("PASS" if passed else "NOT CONFIRMED (inspect raw response)")

    print("\nTwo-image/order check:", "PASS" if all_passed else "NOT CONFIRMED")
    print("Passing this check does not establish handwriting verification accuracy.")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
