"""LVLM-Writer: auditable similarity scores and separate Qwen decisions. Python 3.10+."""
import argparse
import base64
from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
from html import escape
import http.client
from itertools import combinations
import json
import os
from pathlib import Path
import random
import secrets
import re
import sys
import time
import webbrowser

MODEL = "qwen_qwen3.5-9b"
PAIR_SEED = 42
G, I = "Genuine", "Impostor"
SAME, DIFFERENT = "Same", "Different"
# Experiment 2: preserve the structural criteria of the differences-first pilot.
# A and B refer to the first and second image. No labels or scores enter this request.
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
PROMPTS = {"decision": DECISION_PROMPT}


# Experiment 1: independent single-image profiles for the mathematical score.
FIELDS = {
    "slant": "left, upright, right",
    "letter_shape": "rounded, angular",
    "body_proportions": "narrow, balanced, wide",
    "spacing": "tight, moderate, wide",
    "connections": "separate, partial, connected",
    "baseline": "level, rising, falling, wavy",
    "extensions": "short, moderate, long",
}
PROMPTS["profile"] = """Inspect only this handwriting image. Give its dominant visible style for
each field below. Estimate slant relative to the local writing line, spacing
relative to letter width, body proportions as width relative to height, and
extensions as the lengths of ascenders and descenders relative to letter bodies.
Use "mixed" for multiple competing patterns or "unclear" for insufficient
evidence. Ignore words, ink darkness and paper layout. Return only one JSON
object. Each key takes one lowercase string from its list, or "mixed" or "unclear".
No author identification, numbers, comparison or explanation.
""" + "\n".join(f"{key}: {names}" for key,names in FIELDS.items())

PIXEL_KEYS = ("edge_direction", "local_shape", "horizontal_runs")
PIXEL_NAMES = ("Kenar yönü", "Yerel çizgi şekli", "Yatay çizgi uzunluğu")
LVLM_NAMES = ("Eğim", "Harf biçimi", "Harf oranı", "Aralık", "Bağlantı", "Satır çizgisi", "Uzantılar")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def table(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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


def parse(kind, text):
    s = text.strip()
    if kind == "profile":
        if s.startswith("```") and s.endswith("```"):
            s = "\n".join(s.splitlines()[1:-1])
        def unique(items):
            require(len(dict(items)) == len(items), "Duplicate keys.")
            return dict(items)
        obj = json.loads(s, object_pairs_hook=unique)
        require(isinstance(obj, dict) and set(obj) == set(FIELDS), "Expected seven profile fields.")
        for key, names in FIELDS.items():
            require(isinstance(obj[key], str), f"Invalid {key}.")
            obj[key] = obj[key].strip().lower()
            require(obj[key] in names.split(", ") + ["mixed", "unclear"], f"Invalid {key}.")
        return obj
    if kind == "decision":
        decision = {"same": SAME, "same writer": SAME,
                    "different": DIFFERENT, "different writers": DIFFERENT}.get(s.casefold())
        require(decision is not None, "Expected Same or Different.")
        return decision
    raise ValueError("Unknown experiment.")


def infer(kind, inputs, db, hashes, log):
    content = []
    for name in inputs:
        path = (db / name).resolve()
        require(path.is_relative_to(db), "Image outside database.")
        data, mime = png_or_jpeg(path)
        require(hashlib.sha256(data).hexdigest() == hashes[name], "Image changed since preflight.")
        url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": PROMPTS[kind]})
    # One fresh user message per call. No IDs, labels, features or earlier answers.
    payload = dict(model=MODEL, temperature=0.0, max_tokens=2048, stream=False,
                   messages=[{"role": "user", "content": content}])
    started = time.monotonic()
    response = local_api("chat/completions", payload)
    require(response.get("model") == MODEL, f"Unexpected model: {response.get('model')}")
    choice = response["choices"][0]
    raw = choice["message"].get("content")
    record = dict(task=kind, model=MODEL, input_sha256=[hashes[n] for n in inputs],
                  finish_reason=choice.get("finish_reason"), raw_output=raw,
                  seconds=round(time.monotonic()-started, 3))
    try:
        require(record["finish_reason"] != "length" and isinstance(raw, str), "Truncated or missing reply.")
        record["value"] = parse(kind, raw)
    except (ValueError, TypeError) as err:
        record.update(value=None, error=str(err))
    write_json(log, record)
    return record["value"]


def fixed_pair(a, b, hashes):
    # A content-based convention prevents CSV column swaps changing the request.
    # This controls input order, not the underlying model's sensitivity to it.
    require(hashes[a] != hashes[b], "Two identical images in one pair.")
    return tuple(sorted((a, b), key=hashes.__getitem__))


def pixel_profile(raw):
    """Three empirical histograms, without a model, labels, or sampling."""
    from io import BytesIO
    import numpy as np
    from PIL import Image, ImageFilter, ImageOps
    with Image.open(BytesIO(raw)) as im:
        im = ImageOps.exif_transpose(im)
        if "A" in im.getbands() or "transparency" in im.info:
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, "white")
            im.paste(rgba, mask=rgba.getchannel("A"))
        gray = im.convert("L")
        gray.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
    require(min(gray.size) >= 32, "Image too small for a stroke distribution.")
    # Local background subtraction for dark ink on light paper, then Otsu.
    bg = gray.filter(ImageFilter.GaussianBlur(radius=max(3, max(gray.size)/100)))
    contrast = np.maximum(0, np.asarray(bg, dtype=np.int16) - np.asarray(gray, dtype=np.int16))
    levels = np.arange(256)
    hist = np.bincount(contrast.ravel(), minlength=256).astype(float)
    hist /= hist.sum()
    mass = hist.cumsum()
    first = (hist*levels).cumsum()
    between = np.divide((first[-1]*mass - first)**2, mass*(1-mass),
                        out=np.zeros(256), where=(mass>0)&(mass<1-1e-12))
    cutoff = max(8, int(between.argmax()))
    ink = contrast > cutoff
    def neighbors(x):
        return (x[:-2,:-2],x[:-2,1:-1],x[:-2,2:],x[1:-1,2:],
                x[2:,2:],x[2:,1:-1],x[2:,:-2],x[1:-1,:-2])
    # Suppress isolated dots. The one-pixel rim has no complete 3x3 neighbourhood.
    count = sum(u.astype(np.uint8) for u in neighbors(ink))
    ink = np.pad(ink[1:-1,1:-1] & (count>=2), 1)
    require(ink.sum() >= 128 and ink.mean() < 0.5, "Insufficient or excessive foreground.")
    # Boundary patterns: encode the eight occupied neighbors as an 8-bit index.
    codes = sum(u.astype(np.uint8) << i for i,u in enumerate(neighbors(ink)))
    boundary = ink[1:-1,1:-1] & (codes != 255)
    require(boundary.sum()>=64, "Too few boundary pixels.")
    shapes = np.bincount(codes[boundary], minlength=256)
    # Sobel orientation of the contrast gradient at foreground boundaries.
    nw,n,ne,e,se,s,sw,w = neighbors(contrast)
    dx = ne + 2*e + se - nw - 2*w - sw
    dy = sw + 2*s + se - nw - 2*n - ne
    active = boundary & ((dx!=0)|(dy!=0))
    angles = np.arctan2(dy[active].astype(float),dx[active].astype(float)) % np.pi
    directions = np.histogram(angles, bins=18, range=(0,np.pi))[0]
    def runs(mask):
        starts, ends = np.nonzero(np.diff(np.pad(mask.astype(np.int8), ((0,0),(1,1))), axis=1))
        return ends[1::2]-ends[::2]
    # Normalize horizontal lengths by a typical run size to reduce scale effects.
    h, v = runs(ink), runs(ink.T)
    unit = float(np.median(np.concatenate([h,v])))
    lengths = np.histogram(h/unit, bins=[0,.25,.5,.75,1,1.25,1.5,2,2.5,3,4,6,8,12,16,np.inf])[0]
    vectors = dict(zip(PIXEL_KEYS, (directions, shapes, lengths)))
    require(all(x.sum()>0 for x in vectors.values()), "Empty feature distribution.")
    return {"histograms": {k:x.tolist() for k,x in vectors.items()},
            "resized_wh": list(gray.size), "contrast_cutoff":cutoff, "ink_pixels":int(ink.sum()),
            "run_unit":unit}


def overlap(a,b):
    # For normalized distributions, sum(min(p,q)) = 1 - total variation distance.
    import math
    sa,sb = sum(a),sum(b)
    require(len(a)==len(b) and sa>0 and sb>0, "Incompatible histograms.")
    return min(1.0, math.fsum(min(x/sa,y/sb) for x,y in zip(a,b)))


def similarity(a,b,method):
    """No ID, ground truth, seed or decision is an input to this calculation."""
    import math
    keys = PIXEL_KEYS if method=="pixels" else tuple(FIELDS)
    parts = dict.fromkeys(keys)
    if a is not None and b is not None:
        for key in keys:
            if method == "pixels":
                parts[key] = overlap(a["histograms"][key], b["histograms"][key])
            elif a[key] not in ("mixed","unclear") and b[key] not in ("mixed","unclear"):
                parts[key] = float(a[key] == b[key])
    valid = [x for x in parts.values() if x is not None]
    score = round(100*math.fsum(valid)/len(valid),2) if valid else None
    return score, parts


def get_profiles(names, aliases, hashes, db, folder, method):
    profiles = {}
    for idx, name in enumerate(names, 1):
        alias = aliases[name]
        dest = folder / f"profile_{alias}.json"
        if method=="lvlm":
            print(f"[profile {idx}/{len(names)}] {alias}",flush=True)
            profiles[name] = infer("profile", [name], db, hashes, dest)
        else:
            raw = png_or_jpeg(db/name)[0]
            require(hashlib.sha256(raw).hexdigest()==hashes[name], "Image changed.")
            item = {"image":alias, "sha256":hashes[name], "method":method}
            try:
                item["value"] = pixel_profile(raw)
            except (OSError,ValueError) as err:
                item.update(value=None,error=str(err))
                print(f"{alias}: {err}")
            write_json(dest,item)
            profiles[name] = item["value"]
    return profiles


STYLE = """
*{box-sizing:border-box}body{margin:0 auto;max-width:1060px;padding:32px 32px 52px;font:15px/1.5 system-ui,sans-serif;color:#142d46;background:#f3f6fa}
header{margin-bottom:20px}h1{font-size:clamp(25px,4vw,36px);line-height:1.15;letter-spacing:-.8px;margin:10px 0}
h2{font-size:20px;letter-spacing:-.25px;margin:0 0 8px}p{margin:6px 0 12px;color:#465d74}
.tag{color:#196755;letter-spacing:1.6px;font-size:12px;font-weight:750}
section{padding:21px 24px;border:1px solid #d6e0e9;border-radius:14px;background:white;margin:16px 0}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.metrics div{background:#16334e;color:#eef6fa;border-radius:12px;padding:12px 18px;font-size:13px}
b.num{display:block;font-size:29px;font-weight:650;line-height:1.2}
.Genuine{color:#006e66}.Impostor{color:#ac4513}.key{display:inline-flex;align-items:center;font-weight:650;white-space:nowrap;margin-right:20px}
.dot{width:11px;height:11px;background:currentColor;display:inline-block;margin-right:7px}.Genuine .dot{border-radius:50%}
.scroll{overflow-x:auto}svg{display:block;width:100%;min-width:685px;margin:10px 0}svg text{font:13px system-ui;fill:#335068}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:left}th,td{padding:7px 10px;border-bottom:1px solid #e2e8ef}
th{font-size:12px;color:#4e647c;background:#f5f8fc}td{font-size:14px}
small{display:block;color:#546a7e;font-size:13px;margin:8px 0}code{font:14px monospace}tr:last-child td{border-bottom:0}
.ok{font-weight:650;color:#006e66}footer{margin-top:20px;font-size:13px;color:#546a7e}
@media(max-width:680px){body{padding:16px}.metrics{grid-template-columns:1fr 1fr}section{padding:14px}}
@media print{body{padding:0;background:white;print-color-adjust:exact}section{break-inside:avoid}.scroll{overflow:visible}svg{min-width:0}td,th{padding:4px}td{font-size:11px}}
"""
COLORS = {G: "#008579", I: "#d15c20"}


def symbol(group, x, y, tip, radius=4.5):
    color = COLORS[group]
    shape = (f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>' if group == G else
             f'<rect x="{x-radius}" y="{y-radius}" width="{2*radius}" height="{2*radius}" fill="{color}"/>')
    return f"<g><title>{escape(tip)}</title>{shape}</g>"


def legend():
    return "".join(f'<span class="key {g}"><i class="dot"></i>{g} · {desc}</span>'
                   for g, desc in [(G, "Aynı yazar"), (I, "Farklı yazar")])


def grid(pairs, pilot):
    parts = ['<div class="scroll"><svg viewBox="0 0 940 215" role="img" aria-label="804 çiftin sınıfları">']
    for n, (a, b, group) in pairs.items():
        row, col = divmod(n-1, 67)
        x, y = 55 + col * 12.5, 15 + row * 17
        if not col:
            parts.append(f'<text x="39" y="{y+4}" text-anchor="end">{n}</text>')
            parts.append(f'<text x="898" y="{y+4}">{n+66}</text>')
        if n in pilot:
            parts.append(f'<rect x="{x-6}" y="{y-6}" width="12" height="12" rx="2" fill="none" stroke="#132e44" stroke-width="1.5"/>')
        parts.append(symbol(group, x, y, f"Pair {n} · {group} · {writer(a)} / {writer(b)}", 3.9))
    return "".join(parts) + "</svg></div>"


def html_table(head, rows):
    return ('<div class="scroll"><table><thead><tr>' + ''.join('<th>'+escape(str(v))+'</th>' for v in head)
            + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)
            + '</tr>' for row in rows) + '</tbody></table></div>')


def score_graph(rows, pilot):
    parts = ['<div class="scroll"><svg viewBox="0 0 940 334" role="img" aria-label="Çiftlere göre benzerlik skorları">']
    for t in range(0,101,10):
        x = 106 + t * 7.7
        parts.append(f'<path d="M{x} 29V325" stroke="#d7e2ea"/><text x="{x}" y="19" text-anchor="middle">{t}</text>')
    for pos, pid in enumerate(pilot):
        y = 44 + 29*pos
        parts.append(f'<text x="6" y="{y+5}">#{pid}</text><path d="M106 {y}h770" stroke="#edf1f4"/>')
        row = rows[pos]
        score = row["score"]
        if score is not None:
            parts.append(symbol(row["group"],106+score*7.7,y,f"#{pid} · {score}",5.5))
        value = score if score is not None else "—"
        parts.append(f'<text x="923" y="{y+5}" text-anchor="end">{value}</text>')
    return "".join(parts) + "</svg></div>"


def report(path, pairs, pilot, seed, disk, rows=None, method="pixels"):
    counts = [("134","Yazar"),("402","Görsel"),("402","Genuine çift"),("402","Impostor çift")]
    metrics = "".join(f'<div><b class="num">{n}</b>{t}</div>' for n,t in counts)
    reason = ("Bilgisayardaki 402 dosya yolu ve ilk oturum klasörleri kontrol edildi." if disk else
              "Bu rapor yalnızca paylaşılan CSV kayıtlarını doğrular. Dosyalar ve görüntü içerikleri incelenmedi.")
    blocks = [f"""<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LVLM-Writer | Çift kontrolü</title><style>{STYLE}</style><body>
<header><div class="tag">LVLM-WRITER &nbsp; / &nbsp; PİLOT ÇALIŞMA</div>
<h1>Çiftler ve yazar eşleşmeleri</h1>
<p>Her görsel iki genuine ve iki impostor çiftte yer alıyor. Aynı görüntü yolu kendisiyle eşleştirilmemiş ve ters sırada yinelenen çift yok.</p></header>
<div class="metrics">{metrics}</div>
<section><h2>804 çiftin dağılımı</h2>{legend()}
{grid(pairs, pilot)}
<small>Her işaret bir çifti temsil eder. Soldan sağa 67 çiftlik satırlar halinde okunur. Çerçeveli 10 çift pilot örneklemdir. Ayrıntı için işaretin üzerine gel.</small>
<div class="ok">Üretim seed’i {PAIR_SEED} · 804/804 kayıt aynı sıra ve yönle yeniden üretildi.</div>
<p>{reason}</p></section>"""]
    if rows:
        blocks.append(f'<section><h2>Deney 1 · El yazısı benzerliği</h2>{legend()}')
        if method=="pixels":
            explanation = ("Her özellikte iki çizgi dağılımının örtüşmesi hesaplanır. Üç örtüşme yüzdesinin "
                           "aritmetik ortalaması skordur. Bu görsel ölçüm Qwen kullanmaz.")
            keys, titles = PIXEL_KEYS, PIXEL_NAMES
        else:
            explanation = ("Qwen her görseli tek başına tarif eder. Skor, aynı kategoriye sahip özellik sayısının "
                           "karşılaştırılabilen özellik sayısına oranının 100 katıdır. Mixed ve unclear dışarıda kalır.")
            keys, titles = tuple(FIELDS), LVLM_NAMES
        blocks.append(f'<p>{explanation} Bu sayı aynı kişiye ait olma olasılığı değildir.</p>')
        blocks.append(score_graph(rows, pilot))
        blocks.append('<small>Özellik benzerlikleri % olarak verilmiştir. Eksik ölçümler çizgiyle gösterilir.</small>')
        blocks.append(html_table(["Çift", *titles, "Kapsam", "Skor"],[
            [r["pair_id"], *["—" if r[k] is None else round(r[k]*100,2) for k in keys],
             f'{r["valid_features"]}/{len(keys)}',r["score"] if r["score"] is not None else "—"]
            for r in rows]))
        blocks.append('</section>')
    if rows and "decision" in rows[0]:
        blocks.append('<section><h2>Deney 2 · Eşleşme kararı</h2><p>Her çift için model ayrı bir istekte karar verdi. Model skoru ve doğru etiketi görmedi.</p>')
        correct = sum(r["decision_correct"] is True for r in rows)
        wrong = sum(r["decision_correct"] is False for r in rows)
        blocks.append(f'<p><b>{correct} doğru · {wrong} yanlış · {len(rows)-correct-wrong} geçersiz</b></p>')
        blocks.append(html_table(["Çift","Grup","Skor","Beklenen","Model kararı","Sonuç"],[
            [r["pair_id"],r["group"],r["score"] if r["score"] is not None else "—",r["expected"],
             r["decision"] or "—", {True:"Doğru",False:"Yanlış",None:"Geçersiz"}[r["decision_correct"]]]
            for r in rows]))
        blocks.append('<small>Skor yalnızca karşılaştırma için gösterilir. Karar bir skordan türetilmez.</small></section>')
    def short(p):
        return writer(p) + " / " + Path(p).stem
    blocks.append(f'<section><h2>Pilot çiftler · 5 genuine ve 5 impostor</h2><p>Örnekleme seed’i <code>{seed}</code> ile her gruptan 5 farklı çift rastgele seçildi. Aynı seed ile bu seçim tekrarlanabilir.</p>')
    blocks.append(html_table(["Çift","CSV görsel 1","CSV görsel 2","Grup","Etiket"],
        [[p,short(pairs[p][0]),short(pairs[p][1]),pairs[p][2],int(pairs[p][2]==G)] for p in pilot]))
    uses = Counter(n for pid in pilot for n in pairs[pid][:2])
    repeats = ", ".join(f"{short(n)} ({count} kez)" for n, count in uses.items() if count > 1)
    note = "Tekrar eden görseller: " + escape(repeats) if repeats else "Her görsel bir kez seçildi."
    blocks.append(f'<small>20 görsel konumunda {len(uses)} farklı dosya var. {note}</small></section>')
    blocks.append('<footer>LVLM-Writer · Etiketler klasörlerdeki yazar kodlarına göre doğrulandı. Bu kontrol, orijinal dosyaların doğru kişiye atandığını bağımsız olarak kanıtlamaz.</footer></body></html>')
    path.write_text("".join(blocks), encoding="utf-8")

def experiment_summary(rows):
    lines = []
    for group in (G,I):
        items = [r for r in rows if r["group"]==group]
        scores = [r["score"] for r in items if r["score"] is not None]
        mean = f"{sum(scores)/len(scores):.2f}" if scores else "N/A"
        line = f"{group}: score mean {mean} ({len(scores)}/5 valid)"
        if "decision" in rows[0]:
            decisions = Counter(r["decision"] for r in items)
            line += f" | {decisions[SAME]} Same, {decisions[DIFFERENT]} Different, {decisions[None]} invalid"
        lines.append(line)
    if "decision" in rows[0]:
        c = Counter(r["decision_correct"] for r in rows)
        lines.append(f"Decisions: {c[True]} correct, {c[False]} wrong, {c[None]} invalid")
    return lines


def run(args):
    versions = {}
    if args.method=="pixels":
        try:
            import numpy, PIL
            versions = dict(numpy=numpy.__version__, pillow=PIL.__version__)
        except ImportError:
            raise ValueError("Önce çalıştır: python -m pip install numpy Pillow")
    db = args.dataset.resolve()
    root = Path.cwd().resolve()
    if not (root/"pairs.csv").is_file():
        root = Path(__file__).resolve().parent
    csv_path = root / "pairs.csv"
    pairs, images = audit(csv_path)
    print("PAIR CHECK: 134 writers | 402 images | 402 genuine | 402 impostor")
    print(f"Generation seed {PAIR_SEED}: 804/804 reproduced")
    seed = args.seed if args.seed is not None else secrets.randbits(63)
    pilot = sample_pilot(pairs, seed)
    print(f"Sampling seed: {seed}")
    print("Selected pair IDs:", pilot)
    print(f"Repeat this draw with --seed {seed}")
    out = (root / "results").resolve()
    require(out.parent == root and not out.is_relative_to(db), "Unsafe results folder.")
    folder = out / datetime.now().strftime("differences_first_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    print("Output:", folder)
    (folder/"decision_prompt.txt").write_text(DECISION_PROMPT, encoding="utf-8")
    page = folder / "report.html"
    report(page, pairs, pilot, seed, False)
    check_disk(db, images)
    report(page, pairs, pilot, seed, True)
    print("All 402 paths and first-session selections checked.")
    names = list(dict.fromkeys(n for pid in pilot for n in pairs[pid][:2]))
    aliases = {n:f"S{i:02}" for i,n in enumerate(names,1)}
    hashes = {n:hashlib.sha256(png_or_jpeg(db/n)[0]).hexdigest() for n in names}
    require(len(set(hashes.values())) == len(names), "Repeated file contents in separate pilot images. Review the data.")
    plan = [(pid, fixed_pair(*pairs[pid][:2], hashes), pairs[pid][2]) for pid in pilot]
    write_json(folder/"manifest.json", dict(
        model=MODEL if args.method=="lvlm" or not args.scores_only else None,
        temperature=0, pair_seed=PAIR_SEED, strategy="differences_first", method=args.method,
        scores_only=args.scores_only, libraries=versions,
        calculation="100 * mean of normalized histogram intersections" if args.method=="pixels"
                    else "100 * matching categories / comparable categories; omit mixed and unclear",
        sampling_seed=str(seed), python=sys.version.split()[0], pilot_ids=pilot,
        csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(), image_count=len(names),
        input_convention="Ascending SHA-256 digest of original bytes for each pair",
        prompts=PROMPTS, inputs=[dict(pair_id=p, group=g, images=[aliases[a],aliases[b]],
                                     sha256=[hashes[a],hashes[b]]) for p,(a,b),g in plan]))
    if not args.scores_only or args.method=="lvlm":
        models=local_api("models")
        require(any(m.get("id")==MODEL for m in models["data"]), "Load "+MODEL+" in LM Studio first.")
        print("Model:",MODEL,"| temperature 0")
    summary = [f"Sampling seed: {seed}", f"Pilot pair IDs: {pilot}", f"Scoring: {args.method}"]
    profiles = get_profiles(names,aliases,hashes,db,folder,args.method)
    if args.method=="lvlm":
        distinct = {tuple(p[k] for k in FIELDS) for p in profiles.values() if p}
        summary.append(f"Unique Qwen profiles: {len(distinct)} among {sum(bool(p) for p in profiles.values())} valid images")
    rows = []
    for pid,(a,b),group in plan:
        score, parts = similarity(profiles[a], profiles[b], args.method)
        valid = sum(v is not None for v in parts.values())
        rows.append(dict(pair_id=pid,group=group,score=score,valid_features=valid,**parts))
        print(f"[score] Pair {pid} | {score if score is not None else 'INVALID'} | {valid}/{len(parts)} features")
        write_json(folder/f"score_{pid}.json",dict(method=args.method,profiles=[aliases[a],aliases[b]],
                   input_sha256=[hashes[a],hashes[b]],fractional_similarities=parts,
                   valid_features=valid,score=score))
    table(folder/"exp1_scores.csv", [{k:r[k] for k in ("pair_id","group","score")} for r in rows])
    table(folder/"score_details.csv",rows)
    report(page,pairs,pilot,seed,True,rows,args.method)
    if not args.scores_only:
        with (folder/"exp2_decisions.csv").open("x",encoding="utf-8-sig",newline="") as file:
            w = csv.writer(file)
            w.writerow(["pair_id","group","decision","valid"])
            for i, (pid, inputs, group) in enumerate(plan):
                print(f"[decision {i+1}/{len(plan)}] Pair {pid} ",end="",flush=True)
                decision = infer("decision",inputs,db,hashes,folder/f"decision_{pid}.json")
                expected = SAME if group==G else DIFFERENT
                rows[i].update(expected=expected,decision=decision,
                               decision_correct=decision==expected if decision else None)
                w.writerow([pid,group,decision,decision is not None])
                file.flush()
                print(decision if decision else "INVALID")
        table(folder/"comparison.csv", rows)
        report(page,pairs,pilot,seed,True,rows,args.method)
    summary.extend(experiment_summary(rows))
    print("\nWRITER STUDY SUMMARY")
    print("\n".join(summary))
    (folder/"summary.txt").write_text("\n".join(summary)+"\n",encoding="utf-8")
    print("Report:",page)
    if not args.no_open:
        webbrowser.open(page.as_uri())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,help="Repeat a prior sampling seed. Default: fresh random seed on every run.")
    parser.add_argument("--dataset",type=Path,default=Path.home()/"OneDrive"/"Masaüstü"/"Database")
    parser.add_argument("--no-open",action="store_true",help="Do not launch the local HTML report.")
    parser.add_argument("--method", choices=("pixels","lvlm"),default="lvlm",
                        help="pixels: deterministic image baseline. lvlm: aggregate independent Qwen profiles.")
    parser.add_argument("--scores-only",action="store_true",help="Skip the independent decision experiment.")
    options=parser.parse_args()
    if options.seed is not None and options.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        run(options)
    except (OSError,ValueError,TypeError,KeyError,IndexError,RuntimeError,http.client.HTTPException) as exc:
        sys.exit(f"Test durdu: {exc}")
