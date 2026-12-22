"""LVLM-Writer: decision-only experiment with evaluation, using LM Studio and existing pairs.csv."""
import argparse
import base64
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import http.client
from html import escape
from itertools import combinations
import json
import os
from pathlib import Path
import random
import secrets
import re
import sys
import time

MODEL = "qwen_qwen3.5-9b"
PAIR_SEED = 42
G, I = "Genuine", "Impostor"
SAME, DIFFERENT = "Same", "Different"
PREVIOUS_PILOT = [542, 225, 325, 30, 338, 562, 199, 299, 260, 130]



DECISION_PROMPT = """Compare two handwriting images for writer verification.
Inspect both samples separately and give each equal weight. Look for recurring, clearly visible
letter constructions in each sample. Compare the same characters in similar
positions where possible. If a detail cannot be seen, leave it out.

Evaluate differences FIRST. Prioritize recurring structural conflicts in letter
formation over generic similarities such as both samples being legible, evenly
spaced, connected or written on the same baseline. Examples of features to
inspect, only if visible, include loop closure, the construction of arches,
the placement of crossbars relative to stems, entry and exit shapes, joins,
and the proportions of ascenders and descenders.

For each relevant difference, compare what is visible in A versus B for
the same character or feature. Check where it occurs and whether it repeats.
Do not dismiss a conflict as natural variation unless you can point to
comparable variation WITHIN one of the samples. Do not invent a cause.
A spelling change, line wrap, ink darkness, matching text, or shared layout
is not evidence of writer identity. Do not infer pressure or writing speed.

Weigh distinctiveness and recurrence, not the number of items in each list.
- Different writers: clear, recurring structural conflicts outweigh agreements.
- Same writer: distinctive recurring formations agree and no substantial
  recurring conflict remains unexplained. Generic similarities alone do not suffice.

A and B refer to the two images in input order. Neither is the reference.
Choose the better-supported of the two relationships.
Return exactly one word: Same for the same writer or Different for different writers.
Do not include explanations, numbers, JSON or Markdown."""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def writer(path):
    return path.split("/")[0]


def replay(images, seed):
    # Reproduce the original generatePairs() sequence, including rejected shuffles.
    rng = random.Random(seed)
    groups = defaultdict(list)
    for name in sorted(images):
        groups[writer(name)].append(name)
    pairs = [p for group in groups.values() for p in combinations(group, 2)]
    used = set()
    for _ in range(2):
        for attempt in range(10000):
            shuffled = sorted(images)
            rng.shuffle(shuffled)
            candidate = list(zip(shuffled[::2], shuffled[1::2]))
            if any(writer(a) == writer(b) or frozenset((a, b)) in used for a, b in candidate):
                continue
            pairs.extend(candidate)
            used.update(map(frozenset, candidate))
            break
        else:
            raise ValueError("Impostor generation failed.")
    rng.shuffle(pairs)
    return pairs


def audit(csv_path):
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    require(len(rows) == 804, "pairs.csv must have 804 rows.")
    pairs, seen, members = {}, set(), defaultdict(set)
    counts = {G: Counter(), I: Counter()}
    for n, row in enumerate(rows, 1):
        require(row["pair_id"] == str(n), f"Pair ID / row mismatch at {n}.")
        a, b = row["image1"], row["image2"]
        for side, rel in enumerate((a, b), 1):
            require(re.fullmatch(r"E[0-9]+/EA_HW-[0-9-]+/EA_HW[123]\.(jpg|jpeg|png|webp)", rel, re.I),
                    f"Unexpected sample path at pair {n}.")
            require(writer(rel) == row[f"writer{side}"], f"Writer ID mismatch at pair {n}.")
            members[writer(rel)].add(rel)
        key = frozenset((a, b))
        require(a != b and key not in seen, f"Self-pair or duplicate at {n}.")
        seen.add(key)
        same = writer(a) == writer(b)
        group = G if same else I
        require(row["ground_truth"] == str(int(same)) and row["pair_type"] == group,
                f"Ground truth mismatch at pair {n}.")
        pairs[n] = (a, b, group)
        counts[group].update((a, b))
    require(len(members) == 134, "Expected 134 writers.")
    for wid, samples in members.items():
        require(len(samples) == 3 and {Path(s).stem for s in samples} == {"EA_HW1","EA_HW2","EA_HW3"}
                and len({Path(s).parent for s in samples}) == 1, f"Unexpected samples for {wid}.")
    images = sorted(set.union(*members.values()))
    expected = Counter({p: 2 for p in images})
    require(counts[G] == counts[I] == expected, "Expected each image twice in each group.")
    generated = replay(images, PAIR_SEED)
    for pid, (a, b) in enumerate(generated, 1):
        require(pairs[pid][:2] == (a, b), f"Seed {PAIR_SEED} replay mismatch at pair {pid}. CSV unchanged.")
    return pairs, images


def sample_pilot(pairs, seed):
    # A single reproducible stratified draw shared by all tasks and orders.
    rng = random.Random(seed)
    ids = []
    for group in (G, I):
        ids += rng.sample([pid for pid, p in pairs.items() if p[2] == group], 5)
    rng.shuffle(ids)
    require(len(set(ids)) == 10, "Duplicate pilot pairs.")
    return ids


def check_disk(db, images):
    require(db.is_dir(), f"Database folder not found: {db}")
    for wid in sorted(set(map(writer, images))):
        folder = (db / wid).resolve()
        require(folder.is_relative_to(db) and folder.is_dir(), f"Missing writer folder: {wid}")
        sessions = [p for p in folder.iterdir() if p.is_dir() and p.name.startswith("EA_HW-")]
        require(sessions, f"No session for {wid}")
        earliest = min(sessions, key=lambda p: datetime.strptime(p.name[6:], "%d-%m-%Y-%H-%M-%S"))
        require(earliest.resolve().is_relative_to(db), "Session outside database.")
        for rel in (p for p in images if writer(p) == wid):
            path = (db / rel).resolve()
            require(path.is_relative_to(db) and path.is_file() and path.parent == earliest.resolve(),
                    f"Missing file or session mismatch: {rel}")


def png_or_jpeg(path):
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise ValueError(f"Unsupported image: {path.name}")
    return raw, mime


def local_api(endpoint, body=None):
    con = http.client.HTTPConnection("127.0.0.1", 1234, timeout=600)
    headers = {"Content-Type": "application/json"}
    if os.environ.get("LM_STUDIO_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LM_STUDIO_API_KEY"]
    try:
        con.request("GET" if body is None else "POST", "/v1/" + endpoint,
                    body=None if body is None else json.dumps(body).encode(), headers=headers)
        response = con.getresponse()
        if response.status != 200:
            raise RuntimeError(f"LM Studio HTTP {response.status}. Check the local server and model.")
        return json.load(response)
    finally:
        con.close()


def fixed_pair(a, b, hashes):
    # A content-based convention prevents CSV column swaps changing the request.
    # This controls input order, not the underlying model's sensitivity to it.
    require(hashes[a] != hashes[b], "Two identical images in one pair.")
    return tuple(sorted((a, b), key=hashes.__getitem__))


def infer(inputs, db, hashes, log):
    content = []
    for name in inputs:
        path = (db / name).resolve()
        require(path.is_relative_to(db), "Image outside database.")
        data, mime = png_or_jpeg(path)
        require(hashlib.sha256(data).hexdigest() == hashes[name], "Image changed since preflight.")
        url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": DECISION_PROMPT})
    payload = dict(model=MODEL, temperature=0.0, max_tokens=2048, stream=False,
                   messages=[{"role": "user", "content": content}])
    started = time.monotonic()
    response = local_api("chat/completions", payload)
    require(response.get("model") == MODEL, f"Unexpected model: {response.get('model')}")
    choice = response["choices"][0]
    raw = choice["message"].get("content")
    decision = None
    if isinstance(raw, str) and choice.get("finish_reason") != "length":
        decision = {"same": SAME, "same writer": SAME,
                    "different": DIFFERENT, "different writers": DIFFERENT}.get(raw.strip().casefold())
    write_json(log, dict(model=MODEL, temperature=0, input_sha256=[hashes[n] for n in inputs],
                         finish_reason=choice.get("finish_reason"), raw_output=raw,
                         decision=decision, seconds=round(time.monotonic()-started, 3)))
    return decision


def evaluate(rows):
    """Positive = Genuine (1). Invalid replies are reported, never guessed."""
    c = Counter((r["ground_truth"], r["predicted_decision"]) for r in rows)
    tp, fp, fn, tn = c[1, 1], c[0, 1], c[1, 0], c[0, 0]
    valid = tp + fp + fn + tn
    total = len(rows)
    def ratio(a, b):
        return a / b if b else None
    return dict(total=total, valid=valid, invalid=total-valid,
                invalid_genuine=c[1, None], invalid_impostor=c[0, None],
                TP=tp, FP=fp, FN=fn, TN=tn,
                accuracy=ratio(tp+tn,total),
                accuracy_valid=ratio(tp+tn,valid), coverage=ratio(valid,total),
                precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn), FAR=ratio(fp,fp+tn), FRR=ratio(fn,fn+tp))


def pct(value):
    return "N/A" if value is None else f"{100*value:.2f}%"


def write_reports(folder, rows):
    # Separate orders: AB and BA are repeated measurements, not independent pairs.
    orders = list(dict.fromkeys(r["order"] for r in rows))
    reports = {o:evaluate([r for r in rows if r["order"]==o]) for o in orders}
    write_json(folder / "metrics.json", reports)
    with (folder / "metrics.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model","order",*next(iter(reports.values()))])
        w.writeheader()
        for order, m in reports.items():
            w.writerow(dict(model=MODEL,order=order,**m))
    if set(orders)=={"AB","BA"}:
        by_id=defaultdict(dict)
        for r in rows:
            by_id[r["pair_id"]][r["order"]]=r
        comparable=[p for p in by_id.values() if set(p)=={"AB","BA"} and all(r["predicted_decision"] is not None for r in p.values())]
        agreed=sum(p["AB"]["predicted_decision"]==p["BA"]["predicted_decision"] for p in comparable)
        both_correct=sum(all(r["predicted_decision"]==r["ground_truth"] for r in p.values()) for p in comparable)
        consistency=dict(unique_pairs=len(by_id),valid_both_orders=len(comparable),agreed=agreed,both_correct=both_correct,agreement=agreed/len(comparable) if comparable else None)
        write_json(folder/"order_consistency.json",consistency)
    else:
        consistency=None
    labels = [("Accuracy (all pairs)","accuracy"),("Accuracy (valid only)","accuracy_valid"),("Precision","precision"),("Recall","recall"),("F1-Score","f1"),("FAR","FAR"),("FRR","FRR"),("Coverage","coverage")]
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>LVLM-Writer | Decision evaluation</title><style>body{font:16px system-ui;color:#17283a;background:#f4f6fa;max-width:900px;margin:auto;padding:28px}section{background:white;border:1px solid #dce3ec;border-radius:12px;padding:22px;margin:18px 0}table{border-collapse:collapse;width:100%;text-align:center}td,th{padding:10px;border-bottom:1px solid #e1e6ec}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}.metric{background:#edf2f7;padding:12px;border-radius:8px}.metric b{display:block;font-size:26px}.bar{height:20px;background:#dfe6ef;border-radius:5px;overflow:hidden}.bar span{display:block;background:#496e9c;height:100%}small{color:#536477}img{width:100%;max-width:650px}</style><h1>LVLM-Writer — Decision-based evaluation</h1>',f'<p>Model: {escape(MODEL)} · Temperature: 0 · No similarity scores</p>']
    summary=[]
    for order,m in reports.items():
        heading=f"Order {order} | {m['total']} requests | {m['valid']} valid | {m['invalid']} invalid"
        summary.append(heading)
        summary.append(f"TP={m['TP']} FP={m['FP']} FN={m['FN']} TN={m['TN']}")
        summary.extend(f"{name}: {pct(m[key])}" for name,key in labels)
        matrix=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 330" font-family="Arial,sans-serif" text-anchor="middle">
        <rect width="640" height="330" fill="white"/><text x="320" y="26" font-size="20" fill="#17283a">Confusion matrix — {escape(order)}</text>
        <text x="320" y="56" font-size="14">Actual class</text><text x="265" y="82">Same (1)</text><text x="465" y="82">Different (0)</text>
        <text x="90" y="142">Predicted</text><text x="90" y="162">Same (1)</text><text x="90" y="237">Predicted</text><text x="90" y="257">Different (0)</text>
        <rect x="170" y="95" width="190" height="90" rx="8" fill="#d9eee6"/><rect x="370" y="95" width="190" height="90" rx="8" fill="#f8e1df"/>
        <rect x="170" y="195" width="190" height="90" rx="8" fill="#f8e1df"/><rect x="370" y="195" width="190" height="90" rx="8" fill="#d9eee6"/>
        <g font-size="23" fill="#17283a"><text x="265" y="147">TP: {m['TP']}</text><text x="465" y="147">FP: {m['FP']}</text><text x="265" y="247">FN: {m['FN']}</text><text x="465" y="247">TN: {m['TN']}</text></g>
        <text x="320" y="312" font-size="13">Invalid excluded from matrix: {m['invalid']} (genuine {m['invalid_genuine']}, impostor {m['invalid_impostor']})</text></svg>'''
        (folder/f"confusion_matrix_{order}.svg").write_text(matrix,encoding="utf-8")
        graph=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 340" font-family="Arial,sans-serif"><rect width="700" height="340" fill="white"/><text x="350" y="25" text-anchor="middle" font-size="20">Decision performance</text>']
        for i,(name,key) in enumerate(labels):
            y=46+i*31
            value=m[key]
            graph.append(f'<text x="5" y="{y+15}" font-size="14">{escape(name)}</text><rect x="180" y="{y}" width="430" height="20" rx="3" fill="#e5e9ef"/>')
            if value is not None:
                graph.append(f'<rect x="180" y="{y}" width="{430*value:.3f}" height="20" rx="3" fill="#496e9c"/>')
            graph.append(f'<text x="620" y="{y+15}" font-size="14">{pct(value)}</text>')
        graph.append('</svg>')
        (folder/f"performance_{order}.svg").write_text(''.join(graph),encoding="utf-8")
        html.append(f'<section><h2>{escape(heading)}</h2><div class="cards">'+''.join(f'<div class="metric">{name}<b>{pct(m[key])}</b></div>' for name,key in labels)+f'</div><img src="confusion_matrix_{order}.svg" alt="Confusion matrix"><img src="performance_{order}.svg" alt="Performance metrics"><p><small>Accuracy (all pairs) counts invalid replies as unsuccessful. Accuracy (valid only), precision, recall, F1, FAR and FRR use valid binary decisions only. Coverage reports how many requests were valid. Undefined ratios are N/A.</small></p></section>')
    if consistency is not None:
        html.append(f'<section><h2>Input-order consistency</h2><p>{consistency["agreed"]}/{consistency["valid_both_orders"]} valid pairs agree: {pct(consistency["agreement"])}. Both orders correct: {consistency["both_correct"]}/{consistency["unique_pairs"]} unique pairs.</p></section>')
    html.append('<section><h2>Pair-level results</h2><table><tr><th>Pair ID</th><th>Order</th><th>Ground truth</th><th>Prediction</th><th>Result</th></tr>')
    for r in rows:
        html.append('<tr>'+''.join(f'<td>{escape(str(r[k] if r[k] is not None else "INVALID"))}</td>' for k in ("pair_id","order","ground_truth","predicted_decision","result"))+'</tr>')
    html.append('</table><p><small>1 = Same writer; 0 = Different writers. EER and a similarity-score ROC curve are not estimated from hard decisions.</small></p></section></html>')
    (folder/"report.html").write_text(''.join(html),encoding="utf-8")
    (folder/"summary.txt").write_text("\n".join(summary)+"\n",encoding="utf-8")
    print("\n"+"\n".join(summary))
    print("Report:",folder/"report.html")


def run(args):
    db = args.dataset.resolve()
    root = Path.cwd().resolve()
    if not (root / "pairs.csv").is_file():
        root = Path(__file__).resolve().parent
    csv_path = root / "pairs.csv"
    pairs, images = audit(csv_path)
    check_disk(db, images)
    print("PAIR CHECK: 134 writers | 402 images | 402 genuine | 402 impostor")
    if args.all:
        pilot = list(pairs)
        seed = None
    elif args.previous_pilot:
        pilot = PREVIOUS_PILOT
        seed = None
    else:
        seed = args.seed if args.seed is not None else secrets.randbits(63)
        pilot = sample_pilot(pairs, seed)
        print(f"Sampling seed: {seed}")
    print("Selected pair IDs:", pilot)
    names = list(dict.fromkeys(n for pid in pilot for n in pairs[pid][:2]))
    hashes = {n: hashlib.sha256(png_or_jpeg(db/n)[0]).hexdigest() for n in names}
    require(len(set(hashes.values())) == len(names), "Duplicate image contents in pilot.")
    jobs = []
    for pid in pilot:
        a, b, group = pairs[pid]
        if args.both_orders:
            jobs.extend([(pid, "AB", (a,b), group), (pid, "BA", (b,a), group)])
        else:
            jobs.append((pid, "fixed", fixed_pair(a,b,hashes), group))
    models = local_api("models")
    require(any(m.get("id") == MODEL for m in models["data"]), "Load " + MODEL + " in LM Studio first.")
    out = (root / "results").resolve()
    require(out.parent == root and not out.is_relative_to(db), "Unsafe results folder.")
    folder = out / datetime.now().strftime("decision_only_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "decision_prompt.txt").write_text(DECISION_PROMPT, encoding="utf-8")
    write_json(folder / "manifest.json", dict(model=MODEL, temperature=0, pair_seed=PAIR_SEED,
        sampling_seed=seed, previous_pilot=args.previous_pilot, full_dataset=args.all, pilot_ids=pilot,
        csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        input_convention="CSV AB and BA" if args.both_orders else "Ascending SHA-256 digest",
        jobs=[dict(pair_id=p, order=o, group=g, images=list(ab), sha256=[hashes[n] for n in ab])
              for p,o,ab,g in jobs]))
    print("Model:", MODEL, "| temperature 0")
    print("Output:", folder)
    rows = []
    with (folder / "decisions.csv").open("x", encoding="utf-8-sig", newline="") as file:
        fields = ["pair_id", "order", "group", "ground_truth", "predicted_decision", "expected", "decision", "result"]
        w = csv.DictWriter(file, fieldnames=fields)
        w.writeheader()
        for i, (pid, order, inputs, group) in enumerate(jobs, 1):
            expected = SAME if group == G else DIFFERENT
            print(f"[decision {i}/{len(jobs)}] Pair {pid} {order} ", end="", flush=True)
            decision = infer(inputs, db, hashes, folder / f"decision_{pid}_{order}.json")
            outcome = "INVALID" if decision is None else ("CORRECT" if decision == expected else "WRONG")
            row = dict(pair_id=pid, order=order, group=group, ground_truth=int(group==G),
                       predicted_decision=None if decision is None else int(decision==SAME),
                       expected=expected, decision=decision or "INVALID", result=outcome)
            rows.append(row)
            w.writerow(row)
            file.flush()
            print(f"| Expected: {expected} | Model: {decision or 'INVALID'} | {outcome}")
    write_reports(folder, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path.home()/"OneDrive"/"Masaüstü"/"Database")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="Evaluate all 804 pairs.")
    selection.add_argument("--seed", type=int, help="Repeat a prior sampling seed.")
    selection.add_argument("--previous-pilot", action="store_true", help="Use the ten IDs from the earlier fixed pilot.")
    parser.add_argument("--both-orders", action="store_true", help="Test each pair in CSV AB and BA order.")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        run(args)
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, http.client.HTTPException) as exc:
        sys.exit(f"Test durdu: {exc}")
