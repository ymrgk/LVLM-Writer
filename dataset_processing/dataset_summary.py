"""LVLM-Writer - Dataset Summary

Combines Dataset Reader, Validator, and Task Classifier results.
Creates simple English-language CSV summaries for later experiments and reports.
Does not read or modify the original Database folder.

Run: python3 dataset_processing/dataset_summary.py
"""

# önceki dosyaların sonuçlarını birleştirir
# ve sayılar arasında tutarsızlık olup olmadığını kontrol eder


from pathlib import Path  # dosya ve klasör yollarıyla çalışır
import csv  # CSV dosyalarını okur ve yazar
from collections import Counter  # uyarı türlerinin kaç kez geçtiğini sayar


# özet oluşturmadan önce bulunması gereken CSV dosyaları
REQUIRED_FILES = [
    "dataset_writers.csv",
    "dataset_samples.csv",
    "validation_summary.csv",
    "validation_issues.csv",
    "classified_handwriting.csv",
    "task_summary.csv",
    "classification_issues.csv",
]

# görevleri her raporda aynı sırayla gösterir
TASK_ORDER = [
    "fixed_task_1",
    "variable_task_2_happy",
    "variable_task_2_sad",
    "fixed_task_2_time_pressure",
]


# CSV dosyasındaki satırları sütun isimleriyle birlikte okur
def read_csv(file_path):
    # DictReader her satırı sütun isimleriyle bir sözlük olarak tutar
    with file_path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


# hazırlanan sonuçları CSV dosyasına kaydeder
def write_csv(file_path, columns, rows):
    # sonuçları sadece outputs klasörüne yazar
    with file_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()  # sütun başlıklarını yazar
        writer.writerows(rows)  # verileri satır satır yazar


# CSV'den okunan bir değeri tam sayıya çevirir
def get_number(value, name):
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        # sayı geçersizse hangi değerde sorun olduğunu gösterir
        raise ValueError(f"Invalid number for {name}: {value}") from error


# önceki üç aşamanın sonuçlarını birleştirerek genel raporu oluşturur
def make_summary(output_folder):
    # gerekli dosyalardan biri eksikse özet oluşturmadan durur
    missing_files = [name for name in REQUIRED_FILES if not (output_folder / name).is_file()]
    if missing_files:
        raise FileNotFoundError("Missing input files: " + ", ".join(missing_files))

    # önceki dosyaların oluşturduğu CSV sonuçlarını okur
    writers = read_csv(output_folder / "dataset_writers.csv")  # bütün yazar bilgileri
    samples = read_csv(output_folder / "dataset_samples.csv")  # bütün görüntü bilgileri
    validation_rows = read_csv(output_folder / "validation_summary.csv")  # doğrulama sayıları
    validation_issues = read_csv(output_folder / "validation_issues.csv")  # hata ve uyarılar
    classified = read_csv(output_folder / "classified_handwriting.csv")  # sınıflandırılmış el yazıları
    task_rows = read_csv(output_folder / "task_summary.csv")  # görev bazındaki sayılar
    classification_issues = read_csv(output_folder / "classification_issues.csv")  # sınıflandırma sorunları

    # doğrulama sonuçlarını metric ve sayı şeklinde bir sözlüğe çevirir
    validation = {
        row["metric"]: get_number(row["value"], row["metric"])
        for row in validation_rows
    }

    # dahil edilen ve dışarıda tutulan yazarları ayırır
    included_writers = [row for row in writers if row["status"] == "included"]
    excluded_writers = [row for row in writers if row["status"] != "included"]

    # analize dahil edilen handwriting görüntülerini bulur
    included_handwriting = [
        row for row in samples
        if row["sample_type"] == "handwriting" and row["status"] == "included"
    ]

    # imzalar writer verification deneylerinde kullanılmasa da sayılarını tutar
    included_signatures = [
        row for row in samples
        if row["sample_type"] == "signature" and row["status"] == "included"
    ]

    # analize dahil edilmeyen handwriting görüntülerini bulur
    excluded_handwriting = [
        row for row in samples
        if row["sample_type"] == "handwriting" and row["status"] != "included"
    ]

    # writer id ve session id birlikte kullanılarak benzersiz oturumları sayar
    included_sessions = {
        (row["writer_id"], row["session_id"])
        for row in included_handwriting
    }

    # önceki doğrulama ve sınıflandırma aşamalarındaki hata sayılarını alır
    validation_errors = validation.get("errors", 0)  # validator hata sayısı
    warning_count = validation.get("warnings", 0)  # validator uyarı sayısı
    image_errors = validation.get("unreadable_included_handwriting", 0)  # okunamayan el yazıları
    classification_errors = len(classification_issues)  # sınıflandırma sorunlarının sayısı

    # önceki aşamalarda hesaplanan sayıların birbiriyle uyumlu olup olmadığını kontrol eder
    checks = [
        # validator ve reader aynı dahil edilen yazar sayısını bulmuş mu
        ("writer_count_matches", validation.get("included_writers") == len(included_writers)),
        # doğrulanan el yazısı sayısı metadata ile aynı mı
        ("image_count_matches", validation.get("readable_included_handwriting") == len(included_handwriting)),
        # dahil edilen bütün el yazıları sınıflandırılmış mı
        ("classified_image_count_matches", len(classified) == len(included_handwriting)),
        # görev bazındaki toplam görüntü sayısı sınıflandırılan sayıya eşit mi
        ("task_count_matches", sum(get_number(row["handwriting_images"], "handwriting_images") for row in task_rows) == len(classified)),
        # aynı sample id birden fazla kez kullanılmış mı
        ("unique_classified_ids", len({row["sample_id"] for row in classified}) == len(classified)),
        # validator hata veya okunamayan dahil edilmiş el yazısı bulmuş mu
        ("no_validation_errors", validation_errors == 0 and image_errors == 0),
        # task classifier herhangi bir sorun bulmuş mu
        ("no_classification_issues", classification_errors == 0),
    ]
    failed_checks = [name for name, passed in checks if not passed]  # başarısız kontroller

    # kontrollerin sonucuna göre pair generation için hazır olma durumunu belirler
    if failed_checks:
        readiness = "review_required"  # başarısız kontrol var
    elif warning_count:
        readiness = "ready_with_warnings"  # hata yok ama uyarılar var
    else:
        readiness = "ready"  # kontrol hatası ve uyarı yok

    # dataset hakkında genel sayıları ve durum bilgilerini tutar
    metrics = [
        ("documented_writers", validation.get("documented_writer_count", "")),
        ("writer_folders_found", len(writers)),
        ("writers_included", len(included_writers)),
        ("writers_excluded", len(excluded_writers)),
        ("included_sessions_with_handwriting", len(included_sessions)),
        ("handwriting_images_included", len(included_handwriting)),
        ("handwriting_images_excluded", len(excluded_handwriting)),
        ("signature_images_included", len(included_signatures)),
        ("handwriting_images_classified", len(classified)),
        ("images_checked_by_validator", validation.get("checked_images", "")),
        ("unreadable_included_handwriting", image_errors),
        ("validation_errors", validation_errors),
        ("validation_warnings", warning_count),
        ("classification_issues", classification_errors),
        ("pair_generation_readiness", readiness),
    ]
    summary_rows = [{"metric": name, "value": value} for name, value in metrics]  # CSV satırları

    # her görev için görüntü yazar ve oturum sayılarını hesaplar
    task_summary = []
    for group in TASK_ORDER:
        rows = [row for row in classified if row["task_group"] == group]  # bu göreve ait görüntüler
        task_summary.append({
            "task_group": group,
            "handwriting_images": len(rows),
            "writers": len({row["writer_id"] for row in rows}),
            "sessions": len({(row["writer_id"], row["session_id"]) for row in rows}),
        })

    # aynı türdeki uyarıları gruplar ve kaç tane olduklarını sayar
    warning_counts = Counter((row["level"], row["issue"]) for row in validation_issues)
    warning_rows = [
        {"level": level, "issue": issue, "count": count}
        for (level, issue), count in sorted(warning_counts.items())
    ]

    # her tutarlılık kontrolünü pass veya fail olarak kaydeder
    check_rows = [
        {"check": name, "result": "pass" if passed else "fail"}
        for name, passed in checks
    ]

    # oluşturulan dört raporu outputs klasörüne kaydeder
    write_csv(output_folder / "dataset_overview.csv", ["metric", "value"], summary_rows)
    write_csv(
        output_folder / "dataset_summary_by_task.csv",
        ["task_group", "handwriting_images", "writers", "sessions"],
        task_summary,
    )
    write_csv(output_folder / "dataset_warning_summary.csv", ["level", "issue", "count"], warning_rows)
    write_csv(output_folder / "dataset_consistency_checks.csv", ["check", "result"], check_rows)

    # genel sonuçları terminalde İngilizce olarak gösterir
    print("\nDATASET SUMMARY COMPLETED")
    print("Writer folders found:", len(writers))
    print("Included writers:", len(included_writers))
    print("Included handwriting images:", len(included_handwriting))
    print("Classified handwriting images:", len(classified))
    print("Included signature images:", len(included_signatures))
    print("Validation errors:", validation_errors)
    print("Validation warnings:", warning_count)
    print("Classification issues:", classification_errors)
    print("Pair generation readiness:", readiness)
    print("Failed consistency checks:", len(failed_checks))
    if failed_checks:
        print("Check names:", ", ".join(failed_checks))
    print("Output folder:", output_folder)
    print("Original Database files were not modified")


# ana proje klasörünü bulur ve özet oluşturma fonksiyonunu başlatır
def main():
    project_folder = Path(__file__).resolve().parent.parent
    output_folder = project_folder / "outputs"

    # gerekli dosya yoksa veya veri hatalıysa İngilizce hata mesajı gösterir
    try:
        make_summary(output_folder)
    except (FileNotFoundError, KeyError, ValueError, OSError) as error:
        raise SystemExit(f"ERROR: {error}") from error


# dosya doğrudan çalıştırıldığında main fonksiyonunu başlatır
if __name__ == "__main__":
    main()
