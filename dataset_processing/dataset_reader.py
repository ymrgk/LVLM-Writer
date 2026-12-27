"""LVLM-Writer - Dataset Reader

Reads the original Database folder without modifying its contents.
Creates CSV metadata files in the outputs folder.
Run: python3 dataset_processing/dataset_reader.py
"""

# Database klasörünü tarar,
# görüntü dosyalarını, yazarları 
# ve oturumları belirler
# Sonuçlarını CSV dosyalarına kaydeder


from pathlib import Path  # dosya ve klasörlerle çalışır --> database klasörlerini taramak için
import csv  # CSV dosyalarını okur, yazar --> sonuçlarımızı kaydetmek için
import re  # Regular Expression	--> dosya adlarını ve Writer ID'leri kontrol etmek için


# dosya adindaki HW numarasini bulmak icin kullaniyoruz
IMAGE_PATTERN = re.compile(r"^(?:[A-Za-z0-9]+_)?HW(\d+)\.jpg$", re.IGNORECASE)
# writer ID bulmak için, subject.txt dosyasında arar
ID_PATTERN = re.compile(r"^\s*#?\s*ID\s*:\s*(E\d{3})\b", re.IGNORECASE | re.MULTILINE)
# sabit değerler ve sütunlar
REQUIRED_HW = {1, 2, 3, 19, 35, 51}

# sample_id: her görüntüyü benzersiz tanımlamak için oluşturduğumuz ID
# writer_id: el yazısını yazan kişinin kimliği
# session_id: görüntünün hangi kayıt oturumunda bulunduğu (Session: o kişiye ait kayıtların bulunduğu oturum klasörü)
# hw_number: görüntünün HW numarası
# sample_type: görüntü el yazısı mı, imza mı
# task: görüntünün hangi görevde oluşturulduğu (Fixed Task 1, Variable Task 2, Fixed Task 2)
# condition: görüntünün deney koşulu (fixed_text, happy_video, sad_video, time_pressure_10s)
# text_type: metnin türü (same_text, free_text, fixed_text veya signature)
# image_path: görüntünün dataset içerisindeki konumu
# status: görüntü analize dahil edilecek mi
SAMPLE_COLUMNS = [
    "sample_id", "writer_id", "session_id", "hw_number",
    "sample_type", "task", "condition", "text_type",
    "image_path", "status",
]
# writer_id: sorunun hangi katılımcıyla ilişkili olduğu
# session_id: sorunun hangi oturumla ilişkili olduğu
# issue: sorunun türü
# details: sorunun açıklaması
ISSUE_COLUMNS = ["writer_id", "session_id", "issue", "details"]
# writer_id: katılımcı klasörünün kimliği
# subject_ids: subject.txt dosyalarından okunan kimlikler
# session_count: Katılımcının oturum klasörü sayısı
# status: katılımcı analize alınacak mı
WRITER_COLUMNS = ["writer_id", "subject_ids", "session_count", "status"]

# bu fonksiyon HW numarasına bakarak görüntünün türünü ve görevini belirler
def classify_sample(number):
    # veri setinin aciklamasina gore HW ve SIG ayrimini yapiyoruz
    if number in (1, 2, 3):
        return "handwriting", "Fixed Task 1", "fixed_text", "same_text"
    if 4 <= number <= 18:
        return "signature", "Fixed Task 1", "fixed_text", "signature"
    if number == 19:
        return "handwriting", "Variable Task 2", "happy_video", "free_text"
    if 20 <= number <= 34:
        return "signature", "Variable Task 2", "happy_video", "signature"
    if number == 35:
        return "handwriting", "Variable Task 2", "sad_video", "free_text"
    if 36 <= number <= 50:
        return "signature", "Variable Task 2", "sad_video", "signature"
    if number == 51:
        return "handwriting", "Fixed Task 2", "time_pressure_10s", "fixed_text"
    if 52 <= number <= 66:
        return "signature", "Fixed Task 2", "time_pressure_10s", "signature"
    # dokümandaki aralıkların dışında bir HW numarasıyla karşılaşıldığında kullanılır
    return "unknown", "unknown", "unknown", "unknown"


# bu fonksiyon klasör adı ile subject.txt içindeki Writer ID aynı mı diye kontrol eder
def check_writer_id(writer_folder, issues):
    # subject.txt oturum klasorlerinde bulunabildigi icin alt klasorleri de tarıyoruz
    # rglob() verilen klasörün altındaki bütün klasörlerde arama yapar
    subject_files = sorted(writer_folder.rglob("subject.txt"))
    subject_ids = []

    if not subject_files:
        issues.append([writer_folder.name, "", "missing_subject_file", "subject.txt not found"])

    for subject_file in subject_files:
        try:
            # dosyanın içeriğini okur
            text = subject_file.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            issues.append([writer_folder.name, subject_file.parent.name, "subject_read_error", str(error)])
            continue

        # id eşleşirse listeye eklenir
        match = ID_PATTERN.search(text)
        if match is None:
            issues.append([writer_folder.name, subject_file.parent.name, "missing_subject_id", "ID not found"])
            continue

        subject_ids.append(match.group(1).upper())  # eşleşme varsa

    # herhangi bir subject id klasor adi ile uyusmuyorsa yazari disarida tutar
    mismatch = any(subject_id != writer_folder.name for subject_id in subject_ids)
    if mismatch:
        issues.append([
            writer_folder.name, "", "writer_id_mismatch",
            "folder=" + writer_folder.name + ", subject_ids=" + ", ".join(sorted(set(subject_ids))),
        ])

    # en az bir geçerli subject ID varsa, ve herhangi bir uyuşmazlık yoksa, included olarak işaretler
    status = "included" if subject_ids and not mismatch else "excluded"
    return status, ", ".join(sorted(set(subject_ids)))


# ana veri okuma fonksiyonu
def read_dataset(database_folder):
    samples = []  # bütün tanınan görüntülerin metadata bilgileri
    issues = []  # eksik veya uyuşmayan kayıtlar
    writers = []  # yazar kimlikleri ve oturum sayıları

    # katılımcı klasörlerini bulur
    writer_folders = sorted(
        folder for folder in database_folder.iterdir()
        if folder.is_dir() and re.fullmatch(r"E\d{3}", folder.name)
    )

    # her yazarı kontrol eder
    for writer_folder in writer_folders:
        writer_id = writer_folder.name
        writer_status, subject_ids = check_writer_id(writer_folder, issues)

        # bir yazar birden fazla oturuma sahip olabilir, oturumları bulur
        session_folders = sorted(folder for folder in writer_folder.iterdir() if folder.is_dir())
        writers.append([writer_id, subject_ids, len(session_folders), writer_status])

        if not session_folders:
            issues.append([writer_id, "", "missing_session", "No session folders found"])

        found_hw_numbers = set()

        for session_folder in session_folders:
            session_id = session_folder.name

            # oturumdaki .jpg dosyalarına bakar
            for image_file in sorted(session_folder.iterdir()):
                if image_file.suffix.lower() != ".jpg" or not image_file.is_file():
                    continue

                match = IMAGE_PATTERN.fullmatch(image_file.name)
                if match is None:
                    issues.append([writer_id, session_id, "unknown_filename", image_file.name])
                    continue

                # görüntüyü sınıflandırır
                number = int(match.group(1))
                sample_type, task, condition, text_type = classify_sample(number)

                if sample_type == "unknown":
                    issues.append([writer_id, session_id, "unknown_hw_number", image_file.name])
                    continue

                # dosyanın boş olup olmadığını kontrol eder, görüntünün bozuk olup olmadığını kontrol etmez
                try:
                    empty = image_file.stat().st_size == 0  # boş dosya kontrolü
                except OSError as error:
                    issues.append([writer_id, session_id, "image_access_error", str(error)])
                    empty = True

                if empty:
                    issues.append([writer_id, session_id, "empty_or_unreadable_image", image_file.name])

                if sample_type == "handwriting" and not empty:
                    found_hw_numbers.add(number)

                # dosya yolunu Database klasorune gore kaydediyoruz
                relative_path = image_file.relative_to(database_folder).as_posix()
                sample_id = writer_id + "__" + session_id + "__HW" + str(number)  # sample id oluşturur
                sample_status = writer_status if not empty else "excluded"

                samples.append([
                    sample_id, writer_id, session_id, number,
                    sample_type, task, condition, text_type,
                    relative_path, sample_status,
                ])

        # eksik handwriting görüntülerini kontrol eder (set farkı hesaplayarak)
        missing_numbers = sorted(REQUIRED_HW - found_hw_numbers)
        if missing_numbers:
            missing_text = ", ".join("HW" + str(number) for number in missing_numbers)
            issues.append([writer_id, "", "missing_handwriting", missing_text])

    return samples, writers, issues  # üç liste geri döner


# sonuçları dosyaya kaydeder
def save_csv(file_path, columns, rows):
    # dosyalari yalnizca outputs klasorune kaydediyoruz
    with file_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    # bu dosya ana proje klasorunde herhangi bir yerden calistirilabilir
    project_folder = Path(__file__).resolve().parent.parent
    database_folder = project_folder / "Database"
    output_folder = project_folder / "outputs"

    if not database_folder.is_dir():
        print("ERROR: Database folder not found:", database_folder)
        return

    samples, writers, issues = read_dataset(database_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    # 3 CSV dosyasını kaydeder
    save_csv(output_folder / "dataset_samples.csv", SAMPLE_COLUMNS, samples)
    save_csv(output_folder / "dataset_writers.csv", WRITER_COLUMNS, writers)
    save_csv(output_folder / "dataset_issues.csv", ISSUE_COLUMNS, issues)

    # sonuçlar hesaplanır
    included_writers = sum(row[3] == "included" for row in writers)  
    handwriting_count = sum(row[4] == "handwriting" and row[9] == "included" for row in samples)
    signature_count = sum(row[4] == "signature" and row[9] == "included" for row in samples)

    print("\nDATASET READER COMPLETED")
    print("Writer folders found:", len(writers))
    print("Writers included:", included_writers)
    print("Writers excluded for review:", len(writers) - included_writers)
    print("Handwriting images included:", handwriting_count)
    print("Signature images included:", signature_count)
    print("Validation notes:", len(issues))
    print("Output folder:", output_folder)
    print("Original Database files were not modified")


if __name__ == "__main__":
    main()
