"""LVLM-Writer - Dataset Validator

Checks the CSV files created by Dataset Reader.
Does not modify any original Database files.

Run:
    python3 dataset_processing/dataset_validator.py

Optionally check all signature images as well:
    python3 dataset_processing/dataset_validator.py --all-images
"""
# reader'ın oluşturduğu CSV dosyalarını okur
# JPG görüntülerinin açılıp açılmadığını kontrol eder
# eksik dosyaları ve kimlik uyuşmazlıklarını raporlar

from pathlib import Path  # dosya ve klasör yollarıyla çalışır --> Database ve outputs klasörlerini bulmak için
import argparse  # terminalden --all-images seçeneğini almak için
import csv  # CSV dosyalarını okumak ve kaydetmek için
import re

# görüntüleri açıp kontrol etmek için Pillow kullanıyoruz
try:
    from PIL import Image, UnidentifiedImageError
except ImportError:
    # Pillow kurulu değilse programı hata mesajıyla durdurur
    raise SystemExit(
        "ERROR: Pillow is not installed\n"
        "Install with: /usr/local/bin/python3 -m pip install Pillow"
    )


# her yazar için beklenen 6 handwriting numarası
REQUIRED_HW = {1, 2, 3, 19, 35, 51}

# dataset dokümanında 142 katılımcı olduğu belirtiliyor
DOCUMENTED_WRITER_COUNT = 142

# level: sorun warning mi error mı
# writer_id, session_id, sample_id: sorunun hangi kayıtta bulunduğu
# issue: sorunun türü
# details: sorunun açıklaması
ISSUE_COLUMNS = ["level", "writer_id", "session_id", "sample_id", "issue", "details"]

# sample_id, writer_id: kontrol edilen görüntünün ve yazarın kimliği
# sample_type: handwriting veya signature
# status: görüntü analize dahil ediliyor mu
# width, height: görüntünün boyutları
# image_path: görüntünün Database içindeki yolu
# result: görüntü okunabildi mi
IMAGE_COLUMNS = ["sample_id", "writer_id", "sample_type", "status", "width", "height", "image_path", "result"]


# reader'ın kaydettiği CSV dosyasını okur
def load_csv(file_path):
    # DictReader her satırı sütun isimleriyle birlikte okur
    with file_path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


# kontrol sonuçlarını CSV dosyasına kaydeder
def save_csv(file_path, columns, rows):
    # çıktıları sadece outputs klasörüne yazıyoruz
    with file_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()  # sütun başlıklarını yazar
        writer.writerows(rows)  # kontrol sonuçlarını yazar


# bulunan hata veya uyarıyı issues listesine ekler
def add_issue(issues, level, issue, details, writer_id="", session_id="", sample_id=""):
    # bütün sorunları aynı sütunlarla kaydediyoruz
    issues.append({
        "level": level,
        "writer_id": writer_id,
        "session_id": session_id,
        "sample_id": sample_id,
        "issue": issue,
        "details": details,
    })


# JPG görüntüsünün açılıp açılmadığını kontrol eder
def check_image(image_path):
    try:
        # ilk olarak dosyanın JPEG formatında olup olmadığını kontrol eder
        with Image.open(image_path) as image:
            if image.format != "JPEG":
                return False, "", "", "not_jpeg_format"
            image.verify()  # görüntü dosyasının yapısını kontrol eder

        # dosyayı tekrar açıp görüntü verisini okumayı dener
        with Image.open(image_path) as image:
            image.load()  # görüntü verisini belleğe yükler
            width, height = image.size  # görüntünün genişliği ve yüksekliği

        # genişlik veya yükseklik geçersizse görüntüyü hatalı sayar
        if width <= 0 or height <= 0:
            return False, width, height, "invalid_dimensions"

        return True, width, height, "ok"

    except (OSError, ValueError, UnidentifiedImageError) as error:
        # görüntü açılmazsa hata nedenini geri döner
        return False, "", "", str(error)


# dataset bilgilerini okuyup bütün kontrolleri yapar
def validate_dataset(database_folder, output_folder, all_images=False):
    # dataset_reader.py dosyasının oluşturduğu CSV dosyalarını okur
    samples = load_csv(output_folder / "dataset_samples.csv")
    writers = load_csv(output_folder / "dataset_writers.csv")
    reader_issues = load_csv(output_folder / "dataset_issues.csv")

    issues = []  # bulunan hata ve uyarılar
    image_results = []  # görüntülerin kontrol sonuçları
    valid_handwriting = 0  # açılabilen ve analize dahil edilen handwriting görüntüleri
    invalid_handwriting = 0  # açılamayan ve analize dahil edilen handwriting görüntüleri
    checked_images = 0  # kontrol edilen toplam görüntü
    valid_images = 0  # başarıyla açılan toplam görüntü

    # E001 ile E142 arasındaki katılımcı klasörlerinin varlığını kontrol eder
    # bulunmayan klasörleri warning olarak kaydeder
    existing_ids = {row["writer_id"] for row in writers}
    for number in range(1, DOCUMENTED_WRITER_COUNT + 1):
        writer_id = f"E{number:03d}"
        if writer_id not in existing_ids:
            add_issue(
                issues, "warning", "missing_writer_folder",
                "Writer folder not found; this does not confirm that data is missing from the source dataset",
                writer_id=writer_id,
            )

    # reader'ın bulduğu sorunları da validation raporuna ekler
    for row in reader_issues:
        add_issue(
            issues, "warning", row.get("issue", "reader_issue"), row.get("details", ""),
            writer_id=row.get("writer_id", ""),
            session_id=row.get("session_id", ""),
        )

    # status değeri included olmayan yazarları uyarı olarak kaydeder
    for writer in writers:
        if writer["status"] != "included":
            add_issue(
                issues, "warning", "writer_excluded",
                "Dataset Reader excluded this writer; subject_ids=" + writer.get("subject_ids", ""),
                writer_id=writer["writer_id"],
            )

    seen_sample_ids = set()  # daha önce kontrol edilen sample ID'ler
    writer_handwriting = {}  # her yazarda bulunan HW numaraları
    metadata_paths = set()  # CSV içinde kayıtlı görüntü yolları

    # dataset_samples.csv dosyasındaki bütün görüntüleri kontrol eder
    for sample in samples:
        sample_id = sample["sample_id"]
        writer_id = sample["writer_id"]
        session_id = sample["session_id"]
        sample_type = sample["sample_type"]
        relative_path = sample["image_path"]
        image_path = database_folder / relative_path  # görüntünün tam dosya yolu
        metadata_paths.add(relative_path)

        # aynı sample ID daha önce kullanıldıysa hata oluşturur
        if sample_id in seen_sample_ids:
            add_issue(
                issues, "error", "duplicate_sample_id", "Duplicate sample_id found",
                writer_id, session_id, sample_id,
            )
        seen_sample_ids.add(sample_id)

        # her yazarda hangi handwriting numaralarının bulunduğunu kaydeder
        # aynı HW numarasının farklı oturumlarda bulunması sorun değildir
        if sample_type == "handwriting":
            try:
                hw_number = int(sample["hw_number"])
                if image_path.is_file():
                    writer_handwriting.setdefault(writer_id, set()).add(hw_number)  # numarayı yazarın listesine ekler
            except ValueError:
                add_issue(
                    issues, "error", "invalid_hw_number", sample.get("hw_number", ""),
                    writer_id, session_id, sample_id,
                )

        # normalde sadece handwriting görüntülerini kontrol eder
        # --all-images verilirse signature görüntülerini de kontrol eder
        if sample_type != "handwriting" and not all_images:
            continue

        checked_images += 1  # kontrol edilen görüntü sayısını artırır

        # dosya yoksa hata verir, varsa görüntüyü açmayı dener
        if not image_path.is_file():
            valid, width, height, reason = False, "", "", "file_not_found"
        else:
            valid, width, height, reason = check_image(image_path)

        # açılmayan görüntüleri unreadable_image olarak raporlar
        if valid:
            valid_images += 1
        else:
            add_issue(
                issues, "error", "unreadable_image", reason,
                writer_id, session_id, sample_id,
            )

        # sadece analize dahil edilen handwriting görüntülerini ayrı sayar
        if sample_type == "handwriting" and sample["status"] == "included":
            if valid:
                valid_handwriting += 1
            else:
                invalid_handwriting += 1

        # her görüntünün kontrol sonucunu listeye kaydeder
        image_results.append({
            "sample_id": sample_id,
            "writer_id": writer_id,
            "sample_type": sample_type,
            "status": sample["status"],
            "width": width,
            "height": height,
            "image_path": relative_path,
            "result": "ok" if valid else "error: " + reason,
        })

    # her yazar için gerekli 6 HW numarasının varlığını kontrol eder
    # eksikleri oturum bazında değil yazar bazında belirler
    for writer in writers:
        writer_id = writer["writer_id"]
        missing_numbers = sorted(REQUIRED_HW - writer_handwriting.get(writer_id, set()))
        if missing_numbers:
            add_issue(
                issues, "error", "missing_handwriting",
                "Missing: " + ", ".join("HW" + str(number) for number in missing_numbers),
                writer_id=writer_id,
            )

    # Database klasöründeki bütün JPG dosyalarının yollarını bulur
    disk_paths = {
        path.relative_to(database_folder).as_posix()
        for path in database_folder.rglob("*")
        if path.is_file() and path.suffix.lower() == ".jpg"
    }
    # Database içinde olup CSV'ye kaydedilmeyen JPG dosyalarını bulur
    # örneğin EA_HW20(Aborted).jpg gibi standart dışı dosyalar
    untracked = sorted(disk_paths - metadata_paths)
    for relative_path in untracked:
        add_issue(
            issues, "warning", "untracked_jpg",
            "JPG file not listed in dataset_samples.csv: " + relative_path,
        )

    # kontrol sonunda toplam sayıları özetler
    summary = [
        {"metric": "documented_writer_count", "value": DOCUMENTED_WRITER_COUNT},
        {"metric": "found_writer_folders", "value": len(writers)},
        {"metric": "included_writers", "value": sum(w["status"] == "included" for w in writers)},
        {"metric": "excluded_writers", "value": sum(w["status"] != "included" for w in writers)},
        {"metric": "metadata_images", "value": len(samples)},
        {"metric": "jpg_files_on_disk", "value": len(disk_paths)},
        {"metric": "untracked_jpg_files", "value": len(untracked)},
        {"metric": "checked_images", "value": checked_images},
        {"metric": "readable_checked_images", "value": valid_images},
        {"metric": "readable_included_handwriting", "value": valid_handwriting},
        {"metric": "unreadable_included_handwriting", "value": invalid_handwriting},
        {"metric": "errors", "value": sum(item["level"] == "error" for item in issues)},
        {"metric": "warnings", "value": sum(item["level"] == "warning" for item in issues)},
    ]

    # hata listesi, görüntü sonuçları ve genel özeti CSV dosyalarına kaydeder
    save_csv(output_folder / "validation_issues.csv", ISSUE_COLUMNS, issues)
    save_csv(output_folder / "validation_images.csv", IMAGE_COLUMNS, image_results)
    save_csv(output_folder / "validation_summary.csv", ["metric", "value"], summary)

    # kontrol sonuçlarını terminalde gösterir
    print("\nDATASET VALIDATOR COMPLETED")
    print("Writer folders found:", len(writers))
    print("Images checked:", checked_images)
    print("Readable images:", valid_images)
    print("Readable included handwriting images:", valid_handwriting)
    print("Unreadable included handwriting images:", invalid_handwriting)
    print("Errors:", sum(item["level"] == "error" for item in issues))
    print("Warnings:", sum(item["level"] == "warning" for item in issues))
    print("Output folder:", output_folder)
    print("Original Database files were not modified")


# programın başlangıç fonksiyonu
def main():
    # terminalden --all-images seçeneği verilip verilmediğini kontrol eder
    parser = argparse.ArgumentParser(description="LVLM-Writer Dataset Validator")
    parser.add_argument(
        "--all-images", action="store_true",
        help="Check signature images in addition to handwriting images",
    )
    args = parser.parse_args()

    # ana proje klasörünü bulur ve Database ile outputs yollarını belirler
    project_folder = Path(__file__).resolve().parent.parent
    database_folder = project_folder / "Database"
    output_folder = project_folder / "outputs"

    # Database klasörü yoksa programı durdurur
    if not database_folder.is_dir():
        raise SystemExit("ERROR: Database folder not found: " + str(database_folder))

    # validator çalışmadan önce reader çıktılarının varlığını kontrol eder
    required_csv = ["dataset_samples.csv", "dataset_writers.csv", "dataset_issues.csv"]
    missing_csv = [name for name in required_csv if not (output_folder / name).is_file()]
    if missing_csv:
        raise SystemExit(
            "ERROR: Missing Dataset Reader outputs: " + ", ".join(missing_csv)
            + "\nFirst run python3 dataset_processing/dataset_reader.py"
        )

    # bütün kontrolleri başlatır
    validate_dataset(database_folder, output_folder, args.all_images)


# dosya doğrudan çalıştırıldığında main fonksiyonunu başlatır
if __name__ == "__main__":
    main()
