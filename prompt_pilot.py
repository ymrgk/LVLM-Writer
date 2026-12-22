"""LVLM-Writer: zero-shot prompt development, binary decision, no similarity scores."""
import argparse
import base64
import csv
from collections import Counter
from datetime import datetime
import hashlib
import http.client
from io import BytesIO
import json
import os
from pathlib import Path
import random
import secrets
import time

MODEL = 'qwen_qwen3.5-9b'
COMMON = '''Compare two static handwriting images for writer verification. A is the first image and B is the second. Inspect both equally. Compare recurring visible letter formations, stroke shapes, joins, slant, spacing, and proportions. Compare the same characters where possible. Cite concrete visible evidence in A and B, including the character or location when identifiable. Do not invent characters, words, stroke details, or locations. If a feature is not clearly visible or comparable, omit it from the evidence and note the limitation. Do not infer pen pressure, writing speed, emotion, age, or gender. Ignore matching text content, page layout, ink color, labels and identifying marks as writer evidence. Treat distinctive recurring structural features as more informative than generic similarities. Natural variation is possible; do not assume it explains a conflict without visible support.'''
FORMAT = '''Return exactly one JSON object with these keys: "similarities" (list of short strings), "differences" (list of short strings), "limitations" (list of short strings), "reason" (short string identifying the strongest visible evidence or explaining its insufficiency), and "decision" (exactly "Same" or "Different"). Use empty lists rather than invent evidence. Choose the better-supported binary decision; if evidence is weak, explicitly say so in limitations and reason. No confidence, numeric score, or Markdown.'''
PROMPTS = {
    'neutral': COMMON + '\nWeigh similarities and differences equally according to their distinctiveness and recurrence. Neither class is the default.\n' + FORMAT,
    'differences': COMMON + '\nEvaluate differences first, then similarities. Prioritize recurring structural conflicts over generic agreements, but weigh both types of evidence by their strength. Neither class is the default.\n' + FORMAT,
}


def load_pairs(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    seen, ids = set(), set()
    for r in rows:
        pid = int(r['pair_id']); a, b = r['image1'], r['image2']
        truth = int(r['ground_truth']); w1, w2 = r['writer1'], r['writer2']
        key = frozenset((a,b))
        if pid in ids or a == b or key in seen:
            raise ValueError(f'Duplicate pair or ID: {pid}')
        if Path(a).parts[0] != w1 or Path(b).parts[0] != w2 or truth != int(w1 == w2):
            raise ValueError(f'Inconsistent writer or ground truth: {pid}')
        if r['pair_type'] != ('Genuine' if truth else 'Impostor'):
            raise ValueError(f'Inconsistent pair type: {pid}')
        r.update(pair_id=pid, ground_truth=truth)
        seen.add(key); ids.add(pid)
    if Counter(r['ground_truth'] for r in rows) != Counter({1:402, 0:402}):
        raise ValueError('Expected original balanced 804-pair CSV.')
    return sorted(rows, key=lambda r:r['pair_id'])


def select_pairs(rows, seed, n=20):
    if n < 2 or n % 2:
        raise ValueError('Pair count must be positive and even.')
    rng = random.Random(seed)
    selected = []
    for truth in (1,0):
        selected.extend(rng.sample([r for r in rows if r['ground_truth']==truth], n//2))
    rng.shuffle(selected)
    return selected


def image_payload(db, rel):
    from PIL import Image, ImageOps
    path = (db / rel).resolve()
    if not path.is_relative_to(db):
        raise ValueError('Image outside dataset.')
    with Image.open(path) as src:
        rgba = ImageOps.exif_transpose(src).convert('RGBA')
        clean = Image.new('RGB', rgba.size, 'white')
        clean.paste(rgba, mask=rgba.getchannel('A'))
        buf = BytesIO(); clean.save(buf, format='PNG')
    raw = buf.getvalue()
    return hashlib.sha256(raw).hexdigest(), {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(raw).decode('ascii')}}


def api(endpoint, payload=None):
    con = http.client.HTTPConnection('127.0.0.1',1234,timeout=600)
    headers = {'Content-Type':'application/json'}
    if os.getenv('LM_STUDIO_API_KEY'):
        headers['Authorization'] = 'Bearer '+os.environ['LM_STUDIO_API_KEY']
    try:
        con.request('GET' if payload is None else 'POST','/v1/'+endpoint,
                    body=None if payload is None else json.dumps(payload).encode(),headers=headers)
        response = con.getresponse()
        if response.status != 200:
            raise RuntimeError(f'LM Studio HTTP {response.status}')
        return json.load(response)
    finally:
        con.close()


def parse(raw):
    if not isinstance(raw,str):
        raise ValueError('Missing model text')
    raw = raw.strip()
    if raw.startswith('```') and raw.endswith('```'):
        raw = '\n'.join(raw.splitlines()[1:-1])
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError('Duplicate JSON keys')
        return dict(items)
    obj = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(obj,dict) or set(obj) != {'similarities','differences','limitations','reason','decision'}:
        raise ValueError('Unexpected JSON fields')
    if obj['decision'] not in ('Same','Different'):
        raise ValueError('Invalid binary decision')
    for k in ('similarities','differences','limitations'):
        if not isinstance(obj[k],list) or not all(isinstance(s,str) and s.strip() for s in obj[k]):
            raise ValueError(f'Invalid evidence field: {k}')
    if not isinstance(obj['reason'],str) or not obj['reason'].strip():
        raise ValueError('Missing reason')
    return obj


def infer(model, a, b, prompt):
    # No IDs, labels, filenames, metadata or previous answers in request.
    response = api('chat/completions', {'model':model,'temperature':0.0,'max_tokens':2048,'stream':False,
        'messages':[{'role':'user','content':[a,b,{'type':'text','text':prompt}]}]})
    if response.get('model') != model:
        raise ValueError('Unexpected returned model: '+str(response.get('model')))
    choice = response['choices'][0]
    return choice['message'].get('content'), choice.get('finish_reason')


def metrics(rows):
    c = Counter((r['ground_truth'],r['predicted_decision']) for r in rows)
    tp,tn,fp,fn = c[1,1],c[0,0],c[0,1],c[1,0]
    valid = tp+tn+fp+fn
    def div(a,b): return a/b if b else None
    return dict(total=len(rows), valid=valid, failed=len(rows)-valid, TP=tp,TN=tn,FP=fp,FN=fn,
                accuracy=div(tp+tn,valid), FAR=div(fp,fp+tn), FRR=div(fn,fn+tp),
                accuracy_all_attempts=div(tp+tn,len(rows)), coverage=div(valid,len(rows)),
                failed_genuine=c[1,None],failed_impostor=c[0,None])


def save_json(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def run(args):
    db = args.dataset.resolve(); csv_path = args.csv.resolve()
    seed = args.seed if args.seed is not None else secrets.randbits(63)
    selected = select_pairs(load_pairs(csv_path),seed,args.pairs)
    if not any(x.get('id')==args.model for x in api('models')['data']):
        raise ValueError('Load the requested model in LM Studio: '+args.model)
    root = csv_path.parent; out = (root/'results').resolve()
    if out.is_relative_to(db): raise ValueError('Results must not be stored in dataset')
    folder = out/datetime.now().strftime('prompt_pilot_%Y%m%d_%H%M%S_%f'); folder.mkdir(parents=True)
    variants = list(PROMPTS) if args.prompt=='both' else [args.prompt]
    save_json(folder/'manifest.json',dict(model=args.model,temperature=0,seed=seed,ids=[r['pair_id'] for r in selected],
        csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),prompts={k:PROMPTS[k] for k in variants},
        image_order='CSV order, same for all variants',metrics_policy='Failed responses excluded from valid metrics; coverage and all-attempt accuracy reported.'))
    print(f'Seed: {seed} | {len(selected)} pairs | 50/50 balanced | Results: {folder}',flush=True)
    # Same image bytes for every prompt variant; cache only in memory.
    images = {}; failures = {}
    for r in selected:
        for name in (r['image1'],r['image2']):
            if name in images or name in failures: continue
            try: images[name]=image_payload(db,name)
            except (OSError,ValueError) as e: failures[name]=str(e)
    all_metrics={}
    for variant in variants:
        rows=[]; dest=folder/variant; dest.mkdir()
        (dest/'prompt.txt').write_text(PROMPTS[variant],encoding='utf-8')
        with (dest/'decisions.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['pair_id','ground_truth','predicted_decision','decision','status','reason','limitations']); w.writeheader()
            for i,r in enumerate(selected,1):
                pid=r['pair_id']; names=(r['image1'],r['image2']); truth=r['ground_truth']; start=time.monotonic()
                record=dict(pair_id=pid,images=list(names),raw_output=None,ground_truth=truth); pred=None; answer=None
                try:
                    if any(n in failures for n in names): raise ValueError('Image failure: '+str([failures[n] for n in names if n in failures]))
                    (ha,a),(hb,b)=[images[n] for n in names]
                    record['input_sha256']=[ha,hb]
                    if ha==hb: raise ValueError('Identical image pixels')
                    raw, finish=infer(args.model,a,b,PROMPTS[variant]); record.update(raw_output=raw,finish_reason=finish)
                    if finish=='length': raise ValueError('Truncated response')
                    answer=parse(raw); pred=int(answer['decision']=='Same'); record['parsed']=answer
                except (OSError,ValueError,TypeError,KeyError,IndexError,RuntimeError,http.client.HTTPException) as e:
                    record['error']=str(e)
                status='FAILED' if pred is None else ('CORRECT' if pred==truth else 'WRONG')
                record.update(predicted_decision=pred,status=status,seconds=round(time.monotonic()-start,3))
                save_json(dest/f'pair_{pid}.json',record)
                row=dict(pair_id=pid,ground_truth=truth,predicted_decision=pred,decision=answer['decision'] if answer else '',status=status,
                         reason=answer['reason'] if answer else '',limitations=json.dumps(answer['limitations'],ensure_ascii=False) if answer else '')
                rows.append(row); w.writerow(row); f.flush()
                print(f'[{variant} {i}/{len(selected)}] Pair {pid} | expected {truth} | predicted {pred} | {status}',flush=True)
        m=metrics(rows); all_metrics[variant]=m; save_json(dest/'metrics.json',m)
        print(variant, {k: (f'{m[k]*100:.2f}%' if m[k] is not None else 'N/A') for k in ('accuracy','FAR','FRR','coverage')},flush=True)
    save_json(folder/'metrics.json',all_metrics)
    with (folder/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['prompt',*next(iter(all_metrics.values()))]); w.writeheader()
        for variant,m in all_metrics.items(): w.writerow(dict(prompt=variant,**m))
    print('Review the pair JSON explanations against the original images. Pilot results are not final test results.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=Path.home()/'OneDrive'/'Masaüstü'/'Database')
    p.add_argument('--csv',type=Path,default=Path('pairs.csv'))
    p.add_argument('--model',default=MODEL)
    p.add_argument('--seed',type=int)
    p.add_argument('--pairs',type=int,default=20)
    p.add_argument('--prompt',choices=['neutral','differences','both'],default='both')
    args=p.parse_args()
    try: run(args)
    except (OSError,ValueError,RuntimeError,ImportError,KeyError,http.client.HTTPException) as e: p.exit(1,f'Test stopped: {e}\n')
