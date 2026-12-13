"""LVLM-Writer: send two handwriting images to a local LM Studio model.

Python 3.10+; no pip packages required.
1. Load a vision model in LM Studio and start its local server (port 1234).
2. Run: python lvlm_writer_demo.py image_a.png image_b.png
   Or run without image arguments to choose two files in a window.
3. If necessary: python lvlm_writer_demo.py A.png B.png --model EXACT_MODEL_ID

Every request starts a new conversation. No model training is performed.
The JSON result is saved locally, without copies of the input images.
"""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# Edit this text to compare prompting strategies on the SAME image pairs.
PROMPT = """Compare the handwriting in Image A and Image B.
Decide whether the two samples were likely written by the same writer.

Compare visible letter shapes, proportions, slant, spacing, connections,
and baseline alignment. The text may be the same or different. Matching
words alone are not evidence of the same writer.
Do not infer pen pressure, writing speed, or personality from static images.
Use Uncertain if the images are unclear or contain too little handwriting.

Return only a JSON object with these fields:
- decision: exactly one of Same writer, Different writers, Uncertain
- similarities: a list of short descriptions of visible similarities
- differences: a list of short descriptions of visible differences
- reason: one short sentence explaining the decision
Do not include Markdown fences or any other text.
"""

DECISIONS = {"Same writer", "Different writers", "Uncertain"}


def request_json(base_url, endpoint, api_key="", payload=None, timeout=600):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(base_url.rstrip("/") + endpoint, data=body, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1500]
        raise RuntimeError(f"LM Studio HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(
            "LM Studio connection failed or timed out. Start its local server, "
            "check the base URL, and load a vision model. Details: " + str(exc)
        ) from exc
    except (ValueError, UnicodeError) as exc:
        raise RuntimeError("The server did not return valid JSON.") from exc


def list_models(base_url, api_key):
    response = request_json(base_url, "/models", api_key, timeout=15)
    return [item["id"] for item in response.get("data", []) if "id" in item]


def choose_model(model_ids, requested=None):
    if requested:
        if requested not in model_ids:
            raise RuntimeError("Requested model was not listed by LM Studio: " + requested)
        return requested
    # These are vision families. Other Qwen families can be text-only.
    candidates = [m for m in model_ids if any(
        family in m.lower() for family in ("qwen3.5", "qwen3-vl", "qwen2.5-vl")
    ) and "embed" not in m.lower()]
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(
        "Choose a vision model with --model EXACT_MODEL_ID. "
        "GPT-OSS-20B cannot process these images. Available IDs: "
        + ", ".join(model_ids)
    )


def image_data(path):
    raw = Path(path).read_bytes()
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise ValueError(f"Use a PNG, JPEG or WebP image: {path}")
    encoded = base64.b64encode(raw).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{encoded}"},
    }, {"filename": Path(path).name, "sha256": hashlib.sha256(raw).hexdigest()}


def parse_decision(text):
    # Accept a complete fenced JSON block, but never invent a missing decision.
    clean = text.strip()
    if clean.startswith("```") and clean.endswith("```"):
        lines = clean.splitlines()
        if lines[0].strip().lower() not in ("```", "```json"):
            raise ValueError("Unexpected code block in the model response.")
        clean = "\n".join(lines[1:-1]).strip()
    result = json.loads(clean)
    if not isinstance(result, dict):
        raise ValueError("The model response is not a JSON object.")
    if result.get("decision") not in DECISIONS:
        raise ValueError("Missing or invalid decision.")
    for key in ("similarities", "differences"):
        if not isinstance(result.get(key), list) or not all(
            isinstance(item, str) for item in result[key]
        ):
            raise ValueError(f"Invalid {key}: expected a list of strings.")
    if not isinstance(result.get("reason"), str) or not result["reason"].strip():
        raise ValueError("Missing or invalid reason.")
    return {key: result[key] for key in ("decision", "similarities", "differences", "reason")}


def compare_images(base_url, api_key, model_id, image_a, image_b,
                   prompt=PROMPT, timeout=600):
    content_a, meta_a = image_data(image_a)
    content_b, meta_b = image_data(image_b)
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Image A:"}, content_a,
            {"type": "text", "text": "Image B:"}, content_b,
            {"type": "text", "text": prompt},
        ]}],
        "temperature": 0.0,
        "max_tokens": 2048,
        "stream": False,
    }
    started = time.perf_counter()
    response = request_json(base_url, "/chat/completions", api_key, payload, timeout)
    elapsed = round(time.perf_counter() - started, 3)
    try:
        choice = response["choices"][0]
        raw_output = choice["message"]["content"]
        if not isinstance(raw_output, str):
            raise ValueError("Missing text content.")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError("Unexpected LM Studio response: " + str(response)[:1000]) from exc
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "requested_model": model_id,
        "returned_model": response.get("model", model_id),
        "image_a": meta_a,
        "image_b": meta_b,
        "preprocessing": "Original image bytes; no resizing or cropping by this script.",
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": 2048,
        "finish_reason": choice.get("finish_reason"),
        "elapsed_seconds": elapsed,
        "usage": response.get("usage"),
        "raw_output": raw_output,
        "status": "ok",
    }
    try:
        if choice.get("finish_reason") == "length":
            raise ValueError("Output was cut off at max_tokens; no complete result is accepted.")
        record["result"] = parse_decision(raw_output)
    except (ValueError, TypeError) as exc:
        record["status"] = "invalid_output"
        record["format_error"] = str(exc)
    return record


def pick_images():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        try:
            paths = []
            for label in ("A", "B"):
                path = filedialog.askopenfilename(
                    title=f"LVLM-Writer - Select Image {label}",
                    filetypes=[("Handwriting images", "*.png *.jpg *.jpeg *.webp"),
                               ("All files", "*.*")],
                )
                if not path:
                    raise RuntimeError("Image selection cancelled.")
                paths.append(path)
            return paths
        finally:
            root.destroy()
    except ImportError as exc:
        raise RuntimeError("File picker unavailable. Supply two image paths on the command line.") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", help="Image A and Image B paths")
    parser.add_argument("--model", help="Exact LM Studio model ID")
    parser.add_argument("--base-url", default="http://localhost:1234/v1")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--prompt-file", type=Path, help="Optional UTF-8 prompt file")
    parser.add_argument("--label", choices=["same", "different"], help="Ground truth for logging only")
    parser.add_argument("--timeout", type=int, default=600, help="Response timeout in seconds")
    parser.add_argument("--output", type=Path, help="JSON output path")
    args = parser.parse_args()
    if len(args.images) not in (0, 2):
        parser.error("Supply exactly two images, or no images to open the file picker.")
    if args.timeout <= 0:
        parser.error("--timeout must be positive.")
    api_key = os.environ.get("LM_STUDIO_API_KEY", "")
    try:
        model_ids = list_models(args.base_url, api_key)
        if args.list_models:
            print("\n".join(model_ids) or "No models listed by LM Studio.")
            return 0
        model_id = choose_model(model_ids, args.model)
        paths = args.images or pick_images()
        prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else PROMPT
        if not prompt.strip():
            raise ValueError("The prompt cannot be empty.")
        print("Model:", model_id)
        print("Image A:", paths[0])
        print("Image B:", paths[1])
        print("Comparing images... (CPU offloading may take several minutes)", flush=True)
        # Ground truth is deliberately NOT included in the request sent to the model.
        record = compare_images(args.base_url, api_key, model_id, *paths, prompt, args.timeout)
        record["ground_truth"] = args.label
        if args.label and record.get("result"):
            expected = {"same": "Same writer", "different": "Different writers"}[args.label]
            record["correct"] = record["result"]["decision"] == expected
        output = args.output or Path("results") / (
            "pair_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(record.get("result", {"raw_output": record["raw_output"]}),
                         ensure_ascii=False, indent=2))
        print(f"Elapsed: {record['elapsed_seconds']} seconds")
        print("Saved:", output.resolve())
        if record["status"] != "ok":
            print("Invalid model output:", record["format_error"], file=sys.stderr)
            return 2
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print("Error:", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
