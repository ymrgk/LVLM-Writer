"""LVLM-Writer - Task Classifier

Uses Dataset Reader and Dataset Validator results to prepare four
handwriting groups for later pair generation.

Run: python3 dataset_processing/task_classifier.py
Original Database files are never modified.
"""

# Handwriting görüntülerini Fixed, Happy, Sad
# ve Time Pressure koşullarına ayırır
# Signature görüntülerini deneylerin dışında tutar


from pathlib import Path  # dosya ve klasör yollarıyla çalışır --> outputs klasörünü bulmak için
import csv  # CSV dosyalarını okur, yazar --> önceki sonuçları kullanmak için


# HW numarasına göre görüntünün ait olduğu deney grubunu belirler
TASK_GROUPS = {
    1: "fixed_task_1",
    2: "fixed_task_1",
    3: "fixed_task_1",
    19: "variable_task_2_happy",
    35: "variable_task_2_sad",
    51: "fixed_task_2_time_pressure",
}

# deney gruplarının raporda hangi sırayla gösterileceğini belirler
GROUP_ORDER = [
    "fixed_task_1",
    "variable_task_2_happy",
    "variable_task_2_sad",
    "fixed_task_2_time_pressure",
]

# her deney grubu için beklenen task, condition ve text_type bilgileri
EXPECTED_LABELS = {
    "fixed_task_1": ("Fixed Task 1", "fixed_text", "same_text"),
    "variable_task_2_happy": ("Variable Task 2", "happy_video", "free_text"),
    "variable_task_2_sad": ("Variable Task 2", "sad_video", "free_text"),
    "fixed_task_2_time_pressure": ("Fixed Task 2", "time_pressure_10s", "fixed_text"),
}

# sınıflandırılan görüntüler için CSV sütunları
# sample_id: her görüntünün benzersiz kimliği
# writer_id: görüntünün ait olduğu yazar
# session_id: görüntünün bulunduğu oturum
# hw_number: görüntünün HW numarası
# task_group: görüntünün ait olduğu dört deney grubundan biri
# task: görüntünün ana görevi
# condition: görüntünün deney koşulu
# text_type: yazılan metnin türü
# image_path: görüntünün Database klasöründeki yolu
CLASSIFIED_COLUMNS = [
    "sample_id", "writer_id", "session_id", "hw_number",
    "task_group", "task", "condition", "text_type", "image_path",
]

# task_group: deney grubu
# handwriting_images: gruptaki görüntü sayısı
# writers: gruptaki farklı yazar sayısı
# sessions: gruptaki farklı yazar ve oturum sayısı
SUMMARY_COLUMNS = ["task_group", "handwriting_images", "writers", "sessions"]

# sample_id: sorunla ilgili görüntü
# issue: sorunun türü
# details: sorunun açıklaması
ISSUE_COLUMNS = ["sample_id", "issue", "details"]


# CSV dosyasını okur ve gerekli sütunların olup olmadığını kontrol eder
def load_csv(path, required_columns):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)  # her satırı sütun isimleriyle birlikte okur
        columns = set(reader.fieldnames or [])  # dosyada bulunan sütunlar
        missing = set(required_columns) - columns  # eksik sütunları bulur
        if missing:
            raise ValueError(f"Missing columns in {path.name}: {', '.join(sorted(missing))}")
        return list(reader)  # CSV satırlarını liste olarak geri döner


# sonuçları belirtilen CSV dosyasına kaydeder
def save_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()  # sütun başlıklarını yazar
        writer.writerows(rows)  # bütün veri satırlarını yazar


# görüntüleri doğrular ve dört deney grubuna ayırır
def classify_tasks(output_folder):
    # Dataset Reader ve Validator tarafından oluşturulan dosyaları kullanır
    sample_path = output_folder / "dataset_samples.csv"
    validation_path = output_folder / "validation_images.csv"

    # gerekli CSV dosyaları yoksa hata verir
    for path in (sample_path, validation_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    # görüntü bilgilerini ve doğrulama sonuçlarını okur
    samples = load_csv(sample_path, [
        "sample_id", "writer_id", "session_id", "hw_number", "sample_type",
        "task", "condition", "text_type", "image_path", "status",
    ])
    validation = load_csv(validation_path, ["sample_id", "result", "image_path"])

    # görüntülerin kontrol sonucuna sample_id üzerinden ulaşmak için sözlük oluşturur
    validation_by_id = {row["sample_id"]: row for row in validation}
    classified = []  # deney gruplarına ayrılan handwriting görüntüleri
    issues = []  # sınıflandırma sırasında bulunan sorunlar
    seen_ids = set()  # tekrar eden sample_id değerlerini kontrol etmek için
    excluded_handwriting = 0  # analiz dışında kalan handwriting sayısı
    signatures_skipped = 0  # atlanan signature sayısı

    # bütün görüntüleri tek tek kontrol eder
    for sample in samples:
        # signature görüntülerini deneylere dahil etmez
        if sample["sample_type"] == "signature":
            signatures_skipped += 1
            continue

        # included olmayan handwriting görüntülerini atlar
        if sample["status"] != "included":
            excluded_handwriting += 1
            continue

        # aynı sample_id birden fazla kez varsa sorun olarak kaydeder
        sample_id = sample["sample_id"]
        if sample_id in seen_ids:
            issues.append({
                "sample_id": sample_id,
                "issue": "duplicate_sample_id",
                "details": "Sample ID appears more than once in metadata",
            })
            continue
        seen_ids.add(sample_id)

        # HW numarasını tam sayıya çevirir
        try:
            number = int(sample["hw_number"])
        except ValueError:
            number = -1  # geçersiz numara için kullanılır

        # HW numarasına göre deney grubunu bulur
        group = TASK_GROUPS.get(number)
        if sample["sample_type"] != "handwriting" or group is None:
            issues.append({
                "sample_id": sample_id,
                "issue": "unexpected_sample_type_or_number",
                "details": f"type={sample['sample_type']}, HW={sample['hw_number']}",
            })
            continue

        # Reader bilgilerini dataset dokümanında beklenen etiketlerle karşılaştırır
        expected_task, expected_condition, expected_text_type = EXPECTED_LABELS[group]
        current_labels = (sample["task"], sample["condition"], sample["text_type"])
        if current_labels != (expected_task, expected_condition, expected_text_type):
            issues.append({
                "sample_id": sample_id,
                "issue": "label_mismatch",
                "details": "Metadata labels do not match the dataset task definitions",
            })
            continue

        # Validator tarafından başarılı kontrol edilmeyen görüntüleri atlar
        checked = validation_by_id.get(sample_id)
        if checked is None or checked["result"] != "ok":
            issues.append({
                "sample_id": sample_id,
                "issue": "image_not_validated",
                "details": "No successful image validation result",
            })
            continue

        # Reader ve Validator dosya yolları aynı mı kontrol eder
        if checked["image_path"] != sample["image_path"]:
            issues.append({
                "sample_id": sample_id,
                "issue": "image_path_mismatch",
                "details": "Reader and Validator image paths differ",
            })
            continue

        # bütün kontrollerden geçen görüntüyü sınıflandırılanlar listesine ekler
        classified.append({
            "sample_id": sample_id,
            "writer_id": sample["writer_id"],
            "session_id": sample["session_id"],
            "hw_number": number,
            "task_group": group,
            "task": expected_task,
            "condition": expected_condition,
            "text_type": expected_text_type,
            "image_path": sample["image_path"],
        })

    # her deney grubundaki görüntü, yazar ve oturum sayılarını hesaplar
    summary = []
    for group in GROUP_ORDER:
        rows = [row for row in classified if row["task_group"] == group]
        writers = {row["writer_id"] for row in rows}  # aynı yazarı bir kez sayar
        # oturum adları farklı yazarlarda aynı olabilir bu yüzden writer_id de kullanılır
        sessions = {(row["writer_id"], row["session_id"]) for row in rows}
        summary.append({
            "task_group": group,
            "handwriting_images": len(rows),
            "writers": len(writers),
            "sessions": len(sessions),
        })

    # sınıflandırılmış görüntüleri, özetleri ve sorunları CSV dosyalarına kaydeder
    save_csv(output_folder / "classified_handwriting.csv", CLASSIFIED_COLUMNS, classified)
    save_csv(output_folder / "task_summary.csv", SUMMARY_COLUMNS, summary)
    save_csv(output_folder / "classification_issues.csv", ISSUE_COLUMNS, issues)

    # sonuçları terminalde gösterir
    print("\nTASK CLASSIFIER COMPLETED")
    for row in summary:
        print(f"{row['task_group']}: {row['handwriting_images']} images, {row['writers']} writers")
    print("Total classified handwriting images:", len(classified))
    print("Excluded handwriting images:", excluded_handwriting)
    print("Signature images skipped:", signatures_skipped)
    print("Classification issues:", len(issues))
    print("Output folder:", output_folder)
    print("Original Database files were not modified")


def main():
    # script hangi klasörden çalıştırılırsa çalıştırılsın ana proje klasörünü bulur
    project_folder = Path(__file__).resolve().parent.parent
    output_folder = project_folder / "outputs"

    # outputs klasörü yoksa önce Dataset Reader çalıştırılmalı
    if not output_folder.is_dir():
        raise SystemExit("ERROR: outputs folder not found; run Dataset Reader first")

    try:
        classify_tasks(output_folder)
    except (FileNotFoundError, ValueError, OSError) as error:
        raise SystemExit(f"ERROR: {error}") from error


if __name__ == "__main__":
    main()
