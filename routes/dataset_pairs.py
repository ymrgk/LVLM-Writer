"""LVLM-Writer - Researcher Dataset and Pair Generation

Connects the existing dataset and pair generation scripts to the Researcher Portal.
Uses only the local Database folder and shows CSV metadata summaries.
Does not copy, delete, or modify original Database images.
"""

from pathlib import Path  # proje ve CSV dosyalarinin konumlarini bulmak icin
from threading import Lock  # ayni anda iki dataset islemi baslatilmasini engellemek icin
import csv  # hazir raporlari ve pair listelerini okumak icin
import hmac  # form tokenini guvenli sekilde karsilastirmak icin
import subprocess  # mevcut Python dosyalarini yeniden kullanmak icin
import sys  # scriptleri su anki Python ortami ile calistirmak icin

from flask import Blueprint, abort, current_app, redirect, render_template, request, session, url_for


# uygulamanin mevcut proje klasorunu ve rapor klasorunu buluyoruz
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"

# butun dataset islemlerini bu sirayla calistiriyoruz
DATASET_SCRIPTS = [
    "dataset_processing/dataset_reader.py",
    "dataset_processing/dataset_validator.py",
    "dataset_processing/task_classifier.py",
    "dataset_processing/dataset_summary.py",
]

# fixed task icin once genuine sonra impostor pair olusturulmasi gerekiyor
FIXED_PAIR_SCRIPTS = [
    "pair_generation/genuine_pairs.py",
    "pair_generation/impostor_pairs.py",
]

# cross condition icin mevcut tek pair generation dosyasini kullaniyoruz
CROSS_PAIR_SCRIPTS = ["pair_generation/cross_condition_pairs.py"]

# arastirmacinin secebilecegi pair setleri ve kullanilan CSV dosyalari
PAIR_SETS = {
    "fixed": {
        "name": "Fixed Task 1",
        "files": ["genuine_pairs.csv", "impostor_pairs.csv"],
        "scripts": FIXED_PAIR_SCRIPTS,
    },
    "cross": {
        "name": "Cross-Condition",
        "files": ["cross_condition_pairs.csv"],
        "scripts": CROSS_PAIR_SCRIPTS,
    },
    "all": {
        "name": "All Available Pair Sets",
        "files": ["genuine_pairs.csv", "impostor_pairs.csv", "cross_condition_pairs.csv"],
        "scripts": FIXED_PAIR_SCRIPTS + CROSS_PAIR_SCRIPTS,
    },
}

# bir seferde yalnizca bir dataset veya pair islemi calistiriyoruz
processing_lock = Lock()

# bu blueprint sadece researcher adresleri altinda calisiyor
dataset_pairs_blueprint = Blueprint("dataset_pairs", __name__)


# yalnizca giris yapmis arastirmacinin bu sayfalari kullanmasini saglar
def require_researcher():
    if not session.get("researcher_authenticated"):
        abort(403)


# formun bu oturumdan gonderildigini kontrol eder
def require_form_token():
    # token bulunmuyorsa veya dogru degilse islemi baslatmiyoruz
    expected = session.get("csrf_token", "")
    submitted = request.form.get("csrf_token", "")
    if not expected or not hmac.compare_digest(expected, submitted):
        abort(400, description="Invalid form token")


# CSV dosyasini sutun isimleriyle birlikte liste olarak okur
def read_csv(file_path, required_columns=()):
    if not file_path.is_file():
        return []

    with file_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        # eksik veya yanlis CSV basliklarini sessizce kabul etmiyoruz
        missing = set(required_columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing columns in " + file_path.name + ": " + ", ".join(sorted(missing)))
        return list(reader)


# metric ve value sutunlariyla kaydedilmis ozet dosyasini sozluge cevirir
def read_metrics(filename):
    rows = read_csv(OUTPUT_FOLDER / filename, ("metric", "value"))
    return {row["metric"]: row["value"] for row in rows}


# daha once hazirlanan dataset ozetini ve task sayilarini okur
def get_dataset_overview():
    overview = read_metrics("dataset_overview.csv")
    # task bilgileri hazir degilse sayfa bunu bos olarak gosterir
    tasks = read_csv(
        OUTPUT_FOLDER / "dataset_summary_by_task.csv",
        ("task_group", "handwriting_images", "writers", "sessions"),
    )
    warnings = read_csv(
        OUTPUT_FOLDER / "dataset_warning_summary.csv", ("level", "issue", "count")
    )
    return overview, tasks, warnings


# pair dosyalarindaki satir sayisini ve secilen ilk ciftleri bulur
def get_pair_preview(pair_set):
    selected = PAIR_SETS[pair_set]
    total = 0  # secilen setlerdeki toplam pair sayisi
    genuine = 0  # ayni yazara ait pair sayisi
    impostor = 0  # farkli yazarlara ait pair sayisi
    preview_genuine = []  # ilk 5 genuine pair bilgisini tutar
    preview_impostor = []  # ilk 5 impostor pair bilgisini tutar
    sources_found = 0  # mevcut olan pair CSV dosyalarinin sayisi

    for filename in selected["files"]:
        path = OUTPUT_FOLDER / filename
        if not path.is_file():
            continue

        sources_found += 1
        # ground_truth, hw ve pair id bilgilerini ayni formatta okuyoruz
        rows = read_csv(path, ("pair_id", "ground_truth", "hw_1", "hw_2"))
        for row in rows:
            if row["ground_truth"] not in ("0", "1"):
                raise ValueError("Invalid ground truth in " + filename)

            total += 1
            if row["ground_truth"] == "1":
                genuine += 1
            else:
                impostor += 1

            # genuine pair dosyasinda tek writer_id sutunu bulunuyor
            writer_1 = row.get("writer_1_id") or row.get("writer_id", "")
            writer_2 = row.get("writer_2_id") or row.get("writer_id", "")

            # orijinal goruntu yollarini veya JPG dosyalarini sayfaya koymuyoruz
            pair_info = {
                "pair_id": row["pair_id"],
                "writer_1_id": writer_1,
                "writer_2_id": writer_2,
                "hw_1": row["hw_1"],
                "hw_2": row["hw_2"],
                "label": "Genuine" if row["ground_truth"] == "1" else "Impostor",
                "group": "Cross-Condition" if filename.startswith("cross_condition") else "Fixed Task 1",
            }
            # hem genuine hem impostor orneklerini onizlemede gostermek istiyoruz
            if row["ground_truth"] == "1" and len(preview_genuine) < 5:
                preview_genuine.append(pair_info)
            elif row["ground_truth"] == "0" and len(preview_impostor) < 5:
                preview_impostor.append(pair_info)

    # secilen dosyalarin hepsi yoksa eski sonucu tamamlanmis gibi gostermiyoruz
    complete = sources_found == len(selected["files"])
    return {
        "complete": complete,
        "file_count": sources_found,
        "expected_files": len(selected["files"]),
        "total": total,
        "genuine": genuine,
        "impostor": impostor,
        "preview": preview_genuine + preview_impostor,
    }


# mevcut Python scriptlerini komut icine kullanici verisi eklemeden calistirir
def run_scripts(script_paths):
    # islem baslamadan tum Python dosyalarinin mevcut oldugunu kontrol eder
    for relative_path in script_paths:
        if not (PROJECT_FOLDER / relative_path).is_file():
            raise FileNotFoundError("Required Python script not found: " + relative_path)

    for relative_path in script_paths:
        # shell kullanmiyoruz, sadece kendimiz belirledigimiz scriptleri calistiriyoruz
        completed = subprocess.run(
            [sys.executable, str(PROJECT_FOLDER / relative_path)],
            cwd=PROJECT_FOLDER,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        if completed.returncode != 0:
            # hata ciktilarinda bulunabilecek ozel klasor yollarini web sayfasina vermiyoruz
            current_app.logger.error("Script failed: %s; stderr=%s", relative_path, completed.stderr)
            raise RuntimeError("Processing failed at " + Path(relative_path).name + ". Check the terminal output.")


# dataset ve pair bilgilerini gosteren korumali researcher sayfasini acar
@dataset_pairs_blueprint.get("/researcher/dataset")
def dataset_page():
    require_researcher()

    # secilen pair setini sadece tanimladigimiz seceneklerden kabul ediyoruz
    selected_set = request.args.get("pair_set", "fixed")
    if selected_set not in PAIR_SETS:
        selected_set = "fixed"

    try:
        overview, tasks, warnings = get_dataset_overview()
        pairs = get_pair_preview(selected_set)
    except (OSError, ValueError, KeyError) as error:
        current_app.logger.exception("Researcher dataset page failed")
        return render_template(
            "researcher_dataset.html", page_title="Dataset and Pair Generation",
            overview={}, tasks=[], warnings=[], pairs=None,
            pair_sets=PAIR_SETS, selected_set=selected_set,
            error="Metadata files could not be read. Check the terminal output.",
        ), 500

    return render_template(
        "researcher_dataset.html", page_title="Dataset and Pair Generation",
        overview=overview, tasks=tasks, warnings=warnings, pairs=pairs,
        pair_sets=PAIR_SETS, selected_set=selected_set,
        message=request.args.get("message", "") if request.args.get("message") in ("dataset_ready", "pairs_ready") else "",
    )


# var olan yerel Database klasorunu isler ve dataset raporlarini yeniler
@dataset_pairs_blueprint.post("/researcher/dataset/process")
def process_dataset():
    require_researcher()
    require_form_token()

    if not (PROJECT_FOLDER / "Database").is_dir():
        abort(400, description="Local Database folder not found")

    # islem suruyorsa ikinci bir istegin mevcut CSV dosyalarini degistirmesini engeller
    if not processing_lock.acquire(blocking=False):
        abort(409, description="Another dataset operation is running")

    try:
        run_scripts(DATASET_SCRIPTS)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        current_app.logger.exception("Dataset processing failed")
        return render_template(
            "researcher_dataset.html", page_title="Dataset and Pair Generation",
            overview={}, tasks=[], warnings=[], pairs=None,
            pair_sets=PAIR_SETS, selected_set="fixed",
            error="Dataset processing did not finish. Check the terminal output.",
        ), 500
    finally:
        processing_lock.release()

    return redirect(url_for("dataset_pairs.dataset_page", message="dataset_ready"), code=303)


# secilen pair setinin mevcut Python dosyalarini calistirir
@dataset_pairs_blueprint.post("/researcher/pairs/generate")
def generate_pairs():
    require_researcher()
    require_form_token()

    selected_set = request.form.get("pair_set", "")
    if selected_set not in PAIR_SETS:
        abort(400, description="Invalid pair set")

    # dataset tutarlilik kontrollerinin hepsi gecilmeden pair olusturmuyoruz
    checks = read_csv(OUTPUT_FOLDER / "dataset_consistency_checks.csv", ("check", "result"))
    if not checks or any(row["result"] != "pass" for row in checks):
        abort(400, description="Dataset checks must pass before pair generation")

    if not processing_lock.acquire(blocking=False):
        abort(409, description="Another dataset operation is running")

    try:
        run_scripts(PAIR_SETS[selected_set]["scripts"])
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
        current_app.logger.exception("Pair generation failed")
        return render_template(
            "researcher_dataset.html", page_title="Dataset and Pair Generation",
            overview={}, tasks=[], warnings=[], pairs=None,
            pair_sets=PAIR_SETS, selected_set=selected_set,
            error="Pair generation did not finish. Check the terminal output.",
        ), 500
    finally:
        processing_lock.release()

    return redirect(url_for("dataset_pairs.dataset_page", pair_set=selected_set, message="pairs_ready"), code=303)
