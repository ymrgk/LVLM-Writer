"""LVLM-Writer • standard library only • run from the project folder with Python 3.10+."""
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
MATCH, NON = "MATCH", "NON_MATCH"
# Both tasks use exactly the same evidence criteria and different output contracts.
COMMON = """Compare the two handwriting samples as peers. Neither one is a reference.
Base the comparison on visible handwriting, giving both samples equal weight.

Look for repeated instances of the same letters or joins in comparable positions
when available. Compare loop closure, arch shape, crossbar placement, entry and
exit strokes, connections, and the proportions of ascenders and descenders.
Consider slant, spacing and baseline relative to the local writing line.

Give recurring structural differences more weight than generic similarities.
Do not discount a recurring difference as natural variation unless comparable
variation is visible within a sample. An isolated variation in one character
or a change in slant alone is weak evidence. Give recurring distinctive
agreements equal consideration. Weigh specificity and recurrence, not counts.
Use only comparable visible features. Missing detail supports neither conclusion.
Ignore shared words, text length, page layout, ink darkness and scan quality as
identity cues. Do not infer pressure or writing speed.
"""
PROMPTS = {
    "score": COMMON + """
Rate the similarity of the handwriting styles. Use the full 0 to 100 scale:
0 means very dissimilar styles and 100 means very similar styles.
Return only one integer. No words, percent sign, explanation or JSON.""",
    "decision": COMMON + """
Choose the better supported writer relationship from the visible evidence.
MATCH means the same writer. NON_MATCH means different writers.
Return only MATCH or NON_MATCH. No number, explanation or JSON.""",
}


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
    if kind == "score":
        require(re.fullmatch(r"(?:100|[1-9]?[0-9])", s), "Expected an integer 0-100.")
        return int(s)
    if kind == "decision":
        decision = s.upper()
        require(decision in (MATCH, NON), "Expected MATCH or NON_MATCH.")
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


def report(path, pairs, pilot, seed, disk, rows=None):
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
        blocks.append('<p>0 çok farklı, 100 çok benzer. Skorlar modelin değerlendirmesidir. Olasılık olarak yorumlanmaz.</p>')
        blocks.append(score_graph(rows, pilot))
        blocks.append('<small>Her çift için tek bir skor alınır. Geçersiz skorlar boş bırakılır.</small></section>')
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
    for group in (G, I):
        items = [r for r in rows if r["group"] == group]
        scores = [r["score"] for r in items if r["score"] is not None]
        mean = f"{sum(scores)/len(scores):.1f}" if scores else "N/A"
        decisions = Counter(r["decision"] for r in items)
        lines.append(f"{group}: score mean {mean} ({len(scores)}/5 valid) | "
                     f"{decisions[MATCH]} MATCH, {decisions[NON]} NON_MATCH, {decisions[None]} invalid")
    c = Counter(r["decision_correct"] for r in rows)
    lines.append(f"Decisions: {c[True]} correct, {c[False]} wrong, {c[None]} invalid")
    return lines


def run(args):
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
    folder = out / datetime.now().strftime("differences_v2_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    print("Output:", folder)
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
        model=MODEL, temperature=0, pair_seed=PAIR_SEED, strategy="differences_v2",
        sampling_seed=str(seed), python=sys.version.split()[0], pilot_ids=pilot,
        csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(), image_count=len(names),
        input_convention="Ascending SHA-256 digest of original bytes for each pair",
        prompts=PROMPTS, inputs=[dict(pair_id=p, group=g, images=[aliases[a],aliases[b]],
                                     sha256=[hashes[a],hashes[b]]) for p,(a,b),g in plan]))
    models=local_api("models")
    require(any(m.get("id")==MODEL for m in models["data"]), "Load "+MODEL+" in LM Studio first.")
    print("Model:",MODEL,"| temperature 0")
    summary = [f"Sampling seed: {seed}", f"Pilot pair IDs: {pilot}"]
    outputs = {}
    for kind, filename in (("score", "exp1_scores.csv"), ("decision", "exp2_decisions.csv")):
        outputs[kind] = {}
        with (folder/filename).open("x", encoding="utf-8-sig", newline="") as file:
            w = csv.writer(file)
            w.writerow(["pair_id", "group", kind, "valid"])
            for i, (pid, inputs, group) in enumerate(plan, 1):
                print(f"[{kind} {i}/{len(plan)}] Pair {pid} ", end="", flush=True)
                value = infer(kind, inputs, db, hashes, folder/f"{kind}_{pid}.json")
                outputs[kind][pid] = value
                w.writerow([pid, group, value, value is not None])
                file.flush()
                print(value if value is not None else "INVALID")
    rows = []
    for pid, inputs, group in plan:
        score = outputs["score"][pid]
        decision = outputs["decision"][pid]
        expected = MATCH if group == G else NON
        rows.append(dict(pair_id=pid, group=group, expected=expected, score=score,
                         decision=decision, decision_correct=decision==expected if decision else None))
    table(folder/"comparison.csv", rows)
    summary.extend(experiment_summary(rows))
    report(page, pairs, pilot, seed, True, rows)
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
    options=parser.parse_args()
    if options.seed is not None and options.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        run(options)
    except (OSError,ValueError,TypeError,KeyError,IndexError,RuntimeError,http.client.HTTPException) as exc:
        sys.exit(f"Test durdu: {exc}")
