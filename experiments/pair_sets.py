"""LVLM-Writer - Saved Pair Sets"""

import csv
import hashlib
import json
import re
import secrets
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiments.experiment_runner import check_pair_images

# Pair set kimlikleri ve kaynak deney kimlikleri yalnızca bu biçimlerde olabilir.
SET_PATTERN = re.compile(r"PS-[a-f0-9]{16}")
RUN_PATTERN = re.compile(r"zero_shot(?:_web)?_[0-9]{8}_[0-9]{6}_[0-9]{6}")
CATEGORIES = {"fixed", "cross", "all"}

PAIR_FIELDS = [
    "pair_id", "pair_type", "writer_1_id", "writer_2_id",
    "sample_1_id", "sample_2_id", "image_1_path", "image_2_path", "ground_truth",
]

SET_FIELDS = [
    "pair_set_id", "pair_set", "random_seed", "created_at",
    "genuine_count", "impostor_count"
] + PAIR_FIELDS


# Her yeni rastgele seçim için yeni bir seed üretir.
def new_seed():
    return secrets.randbits(32)


# Kayıtlı çiftleri doğrular, gerçek etiketi sayıya dönüştürür ve sırayı korur.
def normalize_pairs(rows):
    pairs = []
    seen = set()

    for row in rows:
        pair = {
            key: str(row[key]) if row.get(key) is not None else ""
            for key in PAIR_FIELDS
        }

        if any(not value.strip() for value in pair.values()):
            raise ValueError("Incomplete pair record")

        if pair["pair_id"] in seen:
            raise ValueError("Duplicate pair ID")

        seen.add(pair["pair_id"])
        truth = pair["ground_truth"]

        if truth not in ("0", "1"):
            raise ValueError("Invalid ground truth")

        if pair["pair_type"] != ("genuine" if truth == "1" else "impostor"):
            raise ValueError("Invalid pair type")

        if (pair["writer_1_id"] == pair["writer_2_id"]) != (truth == "1"):
            raise ValueError("Writer IDs do not match ground truth")

        if (pair["sample_1_id"] == pair["sample_2_id"] or
                pair["image_1_path"] == pair["image_2_path"]):
            raise ValueError("Pair contains the same image twice")

        pair["ground_truth"] = int(truth)
        pairs.append(pair)

    if not pairs:
        raise ValueError("Empty pair set")

    return pairs


# Kullanıcıdan gelen kimlikle proje dışındaki dosyalara erişilmesini engeller.
def set_path(project_folder, set_id):
    if not SET_PATTERN.fullmatch(set_id or ""):
        raise ValueError("Invalid saved pair set ID")

    folder = (project_folder / "outputs" / "pair_sets").resolve()
    path = folder / (set_id + ".csv")

    if path.is_symlink() or path.resolve().parent != folder:
        raise ValueError("Invalid saved pair set path")

    return path


# Kaydedilen sıraya ve çift bilgilerine göre sabit bir set kimliği üretir.
# Aynı kategori ve aynı sıralı çiftler yeniden kaydedilirse ikinci dosya oluşmaz.
def pair_set_id(pair_set, pairs):
    content = json.dumps(
        [pair_set, pairs],
        sort_keys=True,
        ensure_ascii=False
    )

    return "PS-" + hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()[:16]


# Model çalışmadan önce bütün seçilen çiftleri tek CSV dosyasına kaydeder.
# Görüntüleri kopyalamaz; yalnızca mevcut göreli yolları ve etiketleri saklar.
def save_pair_set(project_folder, pair_set, pairs, seed):
    if pair_set not in CATEGORIES or not 0 <= int(seed) < 2**32:
        raise ValueError("Invalid pair set category or seed")

    pairs = normalize_pairs(pairs)
    check_pair_images(project_folder, pairs)

    set_id = pair_set_id(pair_set, pairs)
    path = set_path(project_folder, set_id)

    if path.is_file():
        return load_pair_set(project_folder, set_id)

    path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "pair_set_id": set_id,
        "pair_set": pair_set,
        "random_seed": int(seed),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "genuine_count": sum(p["ground_truth"] == 1 for p in pairs),
        "impostor_count": sum(p["ground_truth"] == 0 for p in pairs),
    }

    # Önce geçici dosyaya yazar; yarım yazılmış CSV görünmesini önler.
    temp = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=path.parent,
            delete=False
        ) as file:
            temp = Path(file.name)

            writer = csv.DictWriter(file, fieldnames=SET_FIELDS)
            writer.writeheader()

            writer.writerows(
                {**metadata, **pair}
                for pair in pairs
            )

        temp.replace(path)

    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

    return metadata, pairs


# CSV başlığını ve set bilgilerini okur; listeleme sırasında tüm çiftleri okumaz.
def read_set_header(path):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not set(SET_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Invalid pair set CSV")

        row = next(reader, None)

    if not row or row["pair_set_id"] != path.stem or row["pair_set"] not in CATEGORIES:
        raise ValueError("Invalid pair set metadata")

    metadata = {
        key: row[key]
        for key in SET_FIELDS[:6]
    }

    for key in ("random_seed", "genuine_count", "impostor_count"):
        metadata[key] = int(metadata[key])

    if (
        not 0 <= metadata["random_seed"] < 2**32
        or min(metadata["genuine_count"], metadata["impostor_count"]) < 0
        or metadata["genuine_count"] + metadata["impostor_count"] == 0
    ):
        raise ValueError("Invalid saved pair counts or seed")

    return metadata


# Tekrar kullanımda rastgele seçim yapılmaz; kayıtlı CSV sırası aynen kullanılır.
def load_pair_set(project_folder, set_id):
    path = set_path(project_folder, set_id)
    metadata = read_set_header(path)

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if any(
        str(row.get(key)) != str(value)
        for row in rows
        for key, value in metadata.items()
    ):
        raise ValueError("Inconsistent saved pair set metadata")

    pairs = normalize_pairs(rows)

    if (
        sum(p["ground_truth"] == 1 for p in pairs) != metadata["genuine_count"]
        or sum(p["ground_truth"] == 0 for p in pairs) != metadata["impostor_count"]
        or pair_set_id(metadata["pair_set"], pairs) != set_id
    ):
        raise ValueError("Saved pair set content has changed")

    check_pair_images(project_folder, pairs)

    return metadata, pairs


# Eski deneylerin özetlerini okur; yalnızca bütün çiftleri kaydedilmiş deneyleri sunar.
def legacy_summary(folder):
    if folder.is_symlink() or not RUN_PATTERN.fullmatch(folder.name):
        raise ValueError("Invalid experiment folder")

    with (folder / "summary.csv").open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        summary = {
            r["metric"]: r["value"]
            for r in csv.DictReader(file)
        }

    if summary.get("pair_set_id") or summary.get("run_status", "completed") != "completed":
        raise ValueError("Not a completed legacy experiment")

    status_path = folder / "web_status.json"

    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))

        if status.get("state") != "completed":
            raise ValueError("Legacy experiment is not completed")

    total = int(summary["selected_pairs"])
    g = int(summary["genuine_pairs"])
    i = int(summary["impostor_pairs"])

    if (
        total <= 0
        or min(g, i) < 0
        or g + i != total
        or int(summary["completed_pairs"]) != total
    ):
        raise ValueError("Legacy experiment has missing pairs")

    category = summary.get("pair_set", "fixed")
    seed = int(summary["random_seed"])

    if category not in CATEGORIES or not 0 <= seed < 2**32:
        raise ValueError("Invalid legacy pair set")

    if not (folder / "predictions.csv").is_file():
        raise FileNotFoundError("Legacy predictions not found")

    return {
        "pair_set": category,
        "random_seed": seed,
        "genuine_count": g,
        "impostor_count": i,
        "created_at": folder.name,
        "pair_set_id": "legacy:" + folder.name
    }


# Eski bir deney seçildiğinde tahmin dosyasındaki çiftleri doğrulayıp ayrı set olarak saklar.
def import_legacy_set(project_folder, run_id):
    if not RUN_PATTERN.fullmatch(run_id or ""):
        raise ValueError("Invalid previous experiment ID")

    folder = project_folder / "outputs" / "experiments" / run_id
    metadata = legacy_summary(folder)

    with (folder / "predictions.csv").open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if any(row.get("run_id") != run_id for row in rows):
        raise ValueError("Legacy run ID mismatch")

    pairs = normalize_pairs(rows)

    if (
        sum(p["ground_truth"] == 1 for p in pairs) != metadata["genuine_count"]
        or sum(p["ground_truth"] == 0 for p in pairs) != metadata["impostor_count"]
    ):
        raise ValueError("Legacy experiment has missing pairs")

    return save_pair_set(
        project_folder,
        metadata["pair_set"],
        pairs,
        metadata["random_seed"]
    )


# Arayüzde kayıtlı setleri ve eski tamamlanmış deneyleri listeler.
# Yeni deneyler set ID üzerinden listelendiği için tekrar kullanım yeni seçenek oluşturmaz.
def list_pair_sets(project_folder):
    folder = project_folder / "outputs" / "pair_sets"
    saved = []

    for path in folder.glob("PS-*.csv"):
        try:
            if SET_PATTERN.fullmatch(path.stem) and not path.is_symlink():
                saved.append(read_set_header(path))

        except (OSError, ValueError, KeyError, TypeError):
            continue

    saved.sort(
        key=lambda item: item["created_at"],
        reverse=True
    )

    legacy = []

    for path in sorted(
        (project_folder / "outputs" / "experiments").glob("zero_shot*"),
        reverse=True
    ):
        try:
            legacy.append(legacy_summary(path))

        except (OSError, ValueError, KeyError, TypeError):
            continue

    return saved, legacy