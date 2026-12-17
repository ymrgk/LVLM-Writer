"""LVLM-Writer - Genuine Pair Generation

Creates genuine same-text handwriting pairs from Fixed Task 1.
Uses the CSV files produced by Dataset Processing.
Does not modify the original Database folder or copy images.

Run: python3 pair_generation/genuine_pairs.py
"""

from pathlib import Path  # dosya ve klasor yollarini bulmak icin
from itertools import combinations  # HW1 HW2 HW3 arasindaki ikili kombinasyonlari olusturmak icin
import csv  # CSV dosyalarini okumak ve kaydetmek icin


# fixed task 1 icin ayni metnin uc farkli el yazisi ornegini kullaniyoruz
REQUIRED_HW = {1, 2, 3}
TASK_GROUP = "fixed_task_1"

# her genuine pair icin kaydedecegimiz bilgiler
# pair_id: olusturulan ciftin benzersiz kimligi
# writer_id: iki goruntunun ait oldugu yazar
# session_id: goruntulerin alindigi oturum
# sample_1_id ve sample_2_id: eslestirilen goruntulerin kimlikleri
# hw_1 ve hw_2: goruntulerin HW numaralari
# task_group: iki goruntunun ait oldugu deney grubu
# comparison_type: ayni metin ve ayni oturum karsilastirmasi
# image_1_path ve image_2_path: goruntulerin Database icindeki yollari
# ground_truth: gercek etiket 1 ise ayni yazar
# label: ciftin genuine oldugunu belirtir
PAIR_COLUMNS = [
    "pair_id", "writer_id", "session_id", "sample_1_id", "sample_2_id",
    "hw_1", "hw_2", "task_group", "comparison_type",
    "image_1_path", "image_2_path", "ground_truth", "label",
]
# eksik oturumlarda hangi sorunun oldugunu kaydetmek icin
ISSUE_COLUMNS = ["writer_id", "session_id", "issue", "details"]


# gerekli CSV dosyasini okur ve beklenen sutunlari kontrol eder
def read_csv(file_path, required_columns):
    # dosya yoksa devam etmeyip hata veriyoruz
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing input file: {file_path}")

    # csv satirlarini sutun isimleriyle birlikte okuyoruz
    with file_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(required_columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {file_path.name}: {', '.join(sorted(missing))}")
        return list(reader)


# olusturulan pair ve ozet bilgilerini CSV dosyasina yazar
def write_csv(file_path, columns, rows):
    # sadece outputs klasorundeki dosyalari yaziyoruz
    with file_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# pair olusturmadan once onceki dataset kontrollerini kontrol eder
def check_previous_steps(output_folder):
    # herhangi bir kontrol basarisizsa pair olusturmuyoruz
    checks = read_csv(
        output_folder / "dataset_consistency_checks.csv", ["check", "result"]
    )
    failed = [row["check"] for row in checks if row["result"] != "pass"]
    if failed:
        raise ValueError("Failed Dataset Processing checks: " + ", ".join(failed))

    # task classifier tarafindan raporlanan sorunlari da kontrol ediyoruz
    issues = read_csv(
        output_folder / "classification_issues.csv", ["sample_id", "issue", "details"]
    )
    if issues:
        raise ValueError("Task classification issues must be resolved first")


# ayni yazara ait fixed task 1 goruntulerinden genuine pair olusturur
def generate_genuine_pairs(output_folder):
    # onceki asamalari kontrol eder ve siniflandirilmis el yazilarini okur
    check_previous_steps(output_folder)
    samples = read_csv(
        output_folder / "classified_handwriting.csv",
        ["sample_id", "writer_id", "session_id", "hw_number", "task_group", "image_path"],
    )

    sessions = {}  # ayni yazar ve ayni oturuma ait HW goruntuleri
    seen_sample_ids = set()  # tekrarlanan sample id degerlerini bulmak icin

    # butun goruntuleri tek tek kontrol ediyoruz
    for sample in samples:
        sample_id = sample["sample_id"]
        if sample_id in seen_sample_ids:
            raise ValueError(f"Duplicate sample ID: {sample_id}")
        seen_sample_ids.add(sample_id)

        # yalnizca fixed task 1 goruntulerini kullaniyoruz
        if sample["task_group"] != TASK_GROUP:
            continue

        # HW numarasini tam sayiya ceviriyoruz
        try:
            number = int(sample["hw_number"])
        except ValueError as error:
            raise ValueError(f"Invalid HW number for {sample_id}") from error

        if number not in REQUIRED_HW:
            raise ValueError(f"Unexpected Fixed Task 1 sample: {sample_id}")

        # ayni yazar farkli oturumlarda yazmis olabilir bu nedenle ikisini birlikte kullaniyoruz
        key = (sample["writer_id"], sample["session_id"])
        session_samples = sessions.setdefault(key, {})
        if number in session_samples:
            raise ValueError(f"Duplicate HW{number} in session: {key}")
        session_samples[number] = sample

    pairs = []  # olusturulan genuine ciftleri
    issues = []  # eksik oturumlarla ilgili sorunlar
    complete_sessions = 0  # HW1 HW2 HW3 bulunan oturum sayisi

    # her oturumdaki uc HW goruntusunun da olup olmadigini kontrol ediyoruz
    for (writer_id, session_id), session_samples in sorted(sessions.items()):
        # HW1 HW2 veya HW3 eksikse o oturumu kullanmiyoruz
        missing_numbers = REQUIRED_HW - set(session_samples)
        if missing_numbers:
            issues.append({
                "writer_id": writer_id,
                "session_id": session_id,
                "issue": "incomplete_fixed_task_1_session",
                "details": "Missing: " + ", ".join(f"HW{n}" for n in sorted(missing_numbers)),
            })
            continue

        complete_sessions += 1  # gerekli uc goruntu de bulundu

        # HW1-HW2 HW1-HW3 ve HW2-HW3 ciftlerini olusturuyoruz
        for number_1, number_2 in combinations(sorted(REQUIRED_HW), 2):
            first = session_samples[number_1]
            second = session_samples[number_2]

            # ayni yazar ve ayni oturum oldugu icin ground truth 1 oluyor
            pairs.append({
                "pair_id": f"G{len(pairs) + 1:06d}",
                "writer_id": writer_id,
                "session_id": session_id,
                "sample_1_id": first["sample_id"],
                "sample_2_id": second["sample_id"],
                "hw_1": number_1,
                "hw_2": number_2,
                "task_group": TASK_GROUP,
                "comparison_type": "same_text_same_session",
                "image_1_path": first["image_path"],
                "image_2_path": second["image_path"],
                "ground_truth": 1,
                "label": "genuine",
            })

    # goruntuleri kopyalamadan yalnizca dosya yollarini CSV icine yaziyoruz
    write_csv(output_folder / "genuine_pairs.csv", PAIR_COLUMNS, pairs)
    write_csv(output_folder / "genuine_pair_issues.csv", ISSUE_COLUMNS, issues)

    # toplam oturum yazar ve genuine pair sayilarini ozetliyoruz
    summary = [
        {"metric": "task_group", "value": TASK_GROUP},
        {"metric": "complete_sessions", "value": complete_sessions},
        {"metric": "unique_writers", "value": len({pair["writer_id"] for pair in pairs})},
        {"metric": "genuine_pairs", "value": len(pairs)},
        {"metric": "incomplete_sessions", "value": len(issues)},
    ]
    write_csv(output_folder / "genuine_pair_summary.csv", ["metric", "value"], summary)

    # terminalde ingilizce ozet sonucunu gosteriyoruz
    print("\nGENUINE PAIR GENERATION COMPLETED")
    print("Task group:", TASK_GROUP)
    print("Complete sessions:", complete_sessions)
    print("Unique writers:", len({pair["writer_id"] for pair in pairs}))
    print("Genuine pairs:", len(pairs))
    print("Incomplete sessions:", len(issues))
    print("Output folder:", output_folder)
    print("Original Database files were not modified")


# dosya dogrudan calistirildiginda pair generation islemini baslatir
def main():
    # dosyanin konumundan projenin ana klasorunu buluyoruz
    project_folder = Path(__file__).resolve().parent.parent
    output_folder = project_folder / "outputs"

    # islem sirasinda hata olursa acik bir mesaj gosteriyoruz
    try:
        generate_genuine_pairs(output_folder)
    except (FileNotFoundError, ValueError, OSError) as error:
        raise SystemExit(f"ERROR: {error}") from error


# dosya dogrudan calistirildiginda main fonksiyonunu cagirir
if __name__ == "__main__":
    main()
