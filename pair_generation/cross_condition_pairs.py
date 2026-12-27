"""LVLM-Writer - Cross-Condition Pair Generation

Creates genuine and impostor handwriting pairs between different task conditions.
Uses the CSV files created by Dataset Processing.
Does not modify or copy images from the original Database folder.

Run: python3 pair_generation/cross_condition_pairs.py
"""

from pathlib import Path  # dosya ve klasor yollarini bulmak icin
from itertools import combinations  # dort kosul arasindaki ikili eslestirmeleri olusturmak icin
import csv  # CSV dosyalarini okumak ve kaydetmek icin
import random  # farkli yazarlari sabit sekilde karistirmak icin


# her kosuldan kullanacagimiz tek bir HW numarasini belirliyoruz
# fixed task 1 icin HW1 kullaniyoruz, HW2 ve HW3 bu dosyada tekrar kullanilmiyor
CONDITIONS = {
    1: "fixed_task_1",
    19: "variable_task_2_happy",
    35: "variable_task_2_sad",
    51: "fixed_task_2_time_pressure",
}
REQUIRED_HW = set(CONDITIONS)  # bir tam oturumda bulunmasi gereken dort goruntu
RANDOM_SEED = 42  # her calistirmada ayni impostor ciftlerini olusturmak icin

# pair_id: olusturulan ciftin benzersiz kimligi
# writer_1_id ve writer_2_id: iki goruntunun ait oldugu yazarlar
# session_1_id ve session_2_id: goruntulerin kaydedildigi oturumlar
# sample_1_id ve sample_2_id: iki goruntunun sample id degerleri
# hw_1 ve hw_2: goruntulerin HW numaralari
# condition_1 ve condition_2: goruntulerin deney kosullari
# comparison_type: farkli kosullarin karsilastirildigini belirtir
# image_1_path ve image_2_path: orijinal goruntulerin Database icindeki yollari
# ground_truth: ayni yazar icin 1, farkli yazar icin 0
# label: genuine veya impostor
# reference_genuine_pair_id: impostor ciftinin karsilik geldigi genuine pair
PAIR_COLUMNS = [
    "pair_id", "writer_1_id", "writer_2_id", "session_1_id", "session_2_id",
    "sample_1_id", "sample_2_id", "hw_1", "hw_2",
    "condition_1", "condition_2", "comparison_type",
    "image_1_path", "image_2_path", "ground_truth", "label",
    "reference_genuine_pair_id",
]
ISSUE_COLUMNS = ["writer_id", "session_id", "issue", "details"]


# CSV dosyasini okur ve gerekli sutunlarin bulunup bulunmadigini kontrol eder
def read_csv(file_path, required_columns):
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing input file: {file_path}")

    with file_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(required_columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {file_path.name}: {', '.join(sorted(missing))}")
        return list(reader)


# pair ve ozet bilgilerini outputs klasorundeki CSV dosyalarina kaydeder
def write_csv(file_path, columns, rows):
    with file_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# onceki dataset kontrolleri basarisizsa yeni pair olusturmaz
def check_previous_steps(output_folder):
    checks = read_csv(output_folder / "dataset_consistency_checks.csv", ["check", "result"])
    failed = [row["check"] for row in checks if row["result"] != "pass"]
    if not checks or failed:
        raise ValueError("Dataset Processing checks are missing or failed: " + ", ".join(failed))

    issues = read_csv(output_folder / "classification_issues.csv", ["sample_id", "issue", "details"])
    if issues:
        raise ValueError("Task classification issues must be resolved first")


# goruntuleri yazar ve oturum bilgisine gore gruplar
def group_sessions(samples):
    sessions = {}  # her oturumda hangi HW goruntulerinin bulundugunu tutar
    seen_ids = set()  # ayni sample id degerinin tekrar kullanilmasini engeller

    for sample in samples:
        sample_id = sample["sample_id"]
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample ID: {sample_id}")
        seen_ids.add(sample_id)

        # bu asamada her kosuldan sadece belirledigimiz tek HW goruntusunu kullaniyoruz
        try:
            number = int(sample["hw_number"])
        except ValueError as error:
            raise ValueError(f"Invalid HW number: {sample_id}") from error

        if number not in REQUIRED_HW:
            continue

        # goruntunun task grubu HW numarasina uygun olmali
        if sample["task_group"] != CONDITIONS[number]:
            raise ValueError(f"Task group mismatch: {sample_id}")

        key = (sample["writer_id"], sample["session_id"])
        session_samples = sessions.setdefault(key, {})
        if number in session_samples:
            raise ValueError(f"Duplicate HW{number} in session: {key}")
        session_samples[number] = sample

    return sessions


# her yazar icin dort kosulu da iceren bir tam oturum secer
def select_complete_sessions(sessions):
    selected = {}  # her yazara ait secilen tam oturumu tutar
    issues = []  # eksik oturumlari ve kullanilmayan ek oturumlari kaydeder

    for (writer_id, session_id), images in sorted(sessions.items()):
        missing = sorted(REQUIRED_HW - set(images))
        if missing:
            # E105 gibi yalnizca HW1 HW2 HW3 iceren ek oturumlari atliyoruz
            issues.append({
                "writer_id": writer_id,
                "session_id": session_id,
                "issue": "incomplete_cross_condition_session",
                "details": "Missing: " + ", ".join(f"HW{number}" for number in missing),
            })
            continue

        if writer_id in selected:
            # bir yazar birden fazla tam oturuma sahipse ilkini kullaniyoruz
            issues.append({
                "writer_id": writer_id,
                "session_id": session_id,
                "issue": "additional_complete_session_skipped",
                "details": "One complete session per writer is used for cross-condition comparisons",
            })
            continue

        selected[writer_id] = (session_id, images)

    if len(selected) < 2:
        raise ValueError("At least two writers with complete sessions are required")

    return selected, issues


# genuine ve impostor pair olusturur
def generate_cross_condition_pairs(output_folder):
    check_previous_steps(output_folder)

    samples = read_csv(
        output_folder / "classified_handwriting.csv",
        ["sample_id", "writer_id", "session_id", "hw_number", "task_group", "image_path"],
    )
    sessions = group_sessions(samples)
    selected, issues = select_complete_sessions(sessions)

    writer_ids = sorted(selected)  # yazar kimliklerini siralar
    random.Random(RANDOM_SEED).shuffle(writer_ids)  # sabit seed ile farkli yazarlari karistirir
    condition_pairs = list(combinations(sorted(REQUIRED_HW), 2))  # 4 kosuldan 6 karsilastirma olusturur
    genuine_pairs = []  # ayni yazara ait ciftler
    impostor_pairs = []  # farkli yazarlara ait ciftler
    used_image_pairs = set()  # ayni goruntu ciftinin tekrar olusmasini engeller

    for index, writer_id in enumerate(writer_ids):
        session_id, images = selected[writer_id]

        # siradaki farkli yazari impostor eslestirmesi icin kullaniyoruz
        other_writer_id = writer_ids[(index + 1) % len(writer_ids)]
        other_session_id, other_images = selected[other_writer_id]

        for hw_1, hw_2 in condition_pairs:
            first = images[hw_1]
            second = images[hw_2]
            other_second = other_images[hw_2]

            genuine_id = f"CG{len(genuine_pairs) + 1:06d}"
            impostor_id = f"CI{len(impostor_pairs) + 1:06d}"

            # iki farkli kosul ayni yazara aitse genuine etiketi veriyoruz
            genuine_pairs.append({
                "pair_id": genuine_id,
                "writer_1_id": writer_id,
                "writer_2_id": writer_id,
                "session_1_id": session_id,
                "session_2_id": session_id,
                "sample_1_id": first["sample_id"],
                "sample_2_id": second["sample_id"],
                "hw_1": hw_1,
                "hw_2": hw_2,
                "condition_1": CONDITIONS[hw_1],
                "condition_2": CONDITIONS[hw_2],
                "comparison_type": "cross_condition",
                "image_1_path": first["image_path"],
                "image_2_path": second["image_path"],
                "ground_truth": 1,
                "label": "genuine",
                "reference_genuine_pair_id": "",
            })

            # ikinci goruntuyu farkli yazardan alarak impostor etiketi veriyoruz
            impostor_pairs.append({
                "pair_id": impostor_id,
                "writer_1_id": writer_id,
                "writer_2_id": other_writer_id,
                "session_1_id": session_id,
                "session_2_id": other_session_id,
                "sample_1_id": first["sample_id"],
                "sample_2_id": other_second["sample_id"],
                "hw_1": hw_1,
                "hw_2": hw_2,
                "condition_1": CONDITIONS[hw_1],
                "condition_2": CONDITIONS[hw_2],
                "comparison_type": "cross_condition",
                "image_1_path": first["image_path"],
                "image_2_path": other_second["image_path"],
                "ground_truth": 0,
                "label": "impostor",
                "reference_genuine_pair_id": genuine_id,
            })

            # genuine ve impostor goruntu ciftlerinin tekrar edilmedigini kontrol ediyoruz
            for sample_1, sample_2 in (
                (first["sample_id"], second["sample_id"]),
                (first["sample_id"], other_second["sample_id"]),
            ):
                image_pair = tuple(sorted((sample_1, sample_2)))
                if image_pair in used_image_pairs:
                    raise ValueError(f"Duplicate image pair: {image_pair}")
                used_image_pairs.add(image_pair)

    # ground truth degerlerini ve yazarlari son kez kontrol ediyoruz
    if any(row["writer_1_id"] != row["writer_2_id"] for row in genuine_pairs):
        raise ValueError("Genuine pair contains different writers")
    if any(row["writer_1_id"] == row["writer_2_id"] for row in impostor_pairs):
        raise ValueError("Impostor pair contains the same writer")
    if len(genuine_pairs) != len(impostor_pairs):
        raise ValueError("Genuine and impostor pair counts do not match")

    pairs = genuine_pairs + impostor_pairs

    # her kosul karsilastirmasindaki genuine ve impostor sayilarini ozetliyoruz
    summary = []
    for hw_1, hw_2 in condition_pairs:
        count_genuine = sum(row["hw_1"] == hw_1 and row["hw_2"] == hw_2 for row in genuine_pairs)
        count_impostor = sum(row["hw_1"] == hw_1 and row["hw_2"] == hw_2 for row in impostor_pairs)
        summary.append({
            "condition_1": CONDITIONS[hw_1],
            "condition_2": CONDITIONS[hw_2],
            "genuine_pairs": count_genuine,
            "impostor_pairs": count_impostor,
            "total_pairs": count_genuine + count_impostor,
        })

    # yalnizca CSV raporlari kaydediyoruz, orijinal goruntulere dokunmuyoruz
    write_csv(output_folder / "cross_condition_pairs.csv", PAIR_COLUMNS, pairs)
    write_csv(
        output_folder / "cross_condition_pair_summary.csv",
        ["condition_1", "condition_2", "genuine_pairs", "impostor_pairs", "total_pairs"],
        summary,
    )
    write_csv(output_folder / "cross_condition_pair_issues.csv", ISSUE_COLUMNS, issues)

    print("\nCROSS-CONDITION PAIR GENERATION COMPLETED")
    print("Complete writers:", len(selected))
    print("Condition combinations:", len(condition_pairs))
    print("Genuine pairs:", len(genuine_pairs))
    print("Impostor pairs:", len(impostor_pairs))
    print("Total cross-condition pairs:", len(pairs))
    print("Skipped sessions:", len(issues))
    print("Output folder:", output_folder)
    print("Original Database files were not modified")


# dosya dogrudan calistirildiginda pair olusturma islemini baslatir
def main():
    # dosyanin konumundan projenin ana klasorunu buluyoruz
    project_folder = Path(__file__).resolve().parent.parent
    output_folder = project_folder / "outputs"

    try:
        generate_cross_condition_pairs(output_folder)
    except (FileNotFoundError, ValueError, OSError) as error:
        raise SystemExit(f"ERROR: {error}") from error


if __name__ == "__main__":
    main()
