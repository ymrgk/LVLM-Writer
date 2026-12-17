"""LVLM-Writer - Impostor Pair Generation

Creates different-writer handwriting pairs for Fixed Task 1.
Matches the number and HW combinations of genuine pairs.
Uses existing CSV metadata without modifying the original Database.

Run: python3 pair_generation/impostor_pairs.py
"""

from pathlib import Path  # dosya ve klasör yollarını bulmak için
import csv  # CSV dosyalarını okumak ve kaydetmek için
import random  # farklı yazarlar arasında aynı eşleştirmeyi oluşturmak için


# her çalıştırmada aynı impostor çiftlerini oluşturmak için sabit değer
RANDOM_SEED = 42  # kod her çalıştığında aynı eşleştirmelerin oluşmasını sağlar
TASK_GROUP = "fixed_task_1"  # sadece ilk sabit metin görevini kullanır
REQUIRED_HW = {1, 2, 3}  # bu görev için gereken el yazısı numaraları

# oluşturulan impostor pair için kaydedeceğimiz bilgiler
# pair_id: her impostor çiftinin benzersiz kimliği
# writer_1_id ve writer_2_id: görüntüleri yazan iki farklı kişi
# session_1_id ve session_2_id: görüntülerin ait olduğu oturumlar
# sample_1_id ve sample_2_id: eşleştirilen iki görüntünün kimlikleri
# hw_1 ve hw_2: karşılaştırılan görüntülerin HW numaraları
# task_group: görüntülerin ait olduğu deney grubu
# comparison_type: aynı metin fakat farklı yazar karşılaştırması
# image_1_path ve image_2_path: iki görüntünün dataset içindeki yolları
# ground_truth: farklı yazarlar için 0
# label: çiftin genuine mi impostor mı olduğu
# reference_genuine_pair_id: hangi genuine pair ile aynı HW düzenini kullandığımız
PAIR_COLUMNS = [
    "pair_id", "writer_1_id", "writer_2_id", "session_1_id", "session_2_id",
    "sample_1_id", "sample_2_id", "hw_1", "hw_2", "task_group",
    "comparison_type", "image_1_path", "image_2_path", "ground_truth",
    "label", "reference_genuine_pair_id",
]
# sorunların hangi yazara ve oturuma ait olduğunu kaydeder
ISSUE_COLUMNS = ["writer_id", "session_id", "issue", "details"]


# CSV dosyasını okur ve gerekli sütunların olup olmadığını kontrol eder
def read_csv(file_path, required_columns):
    # gerekli CSV dosyası yoksa işlemi durdurur
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing input file: {file_path}")

    with file_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        # eksik sütunları set farkı ile bulur
        missing = set(required_columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {file_path.name}: {', '.join(sorted(missing))}")
        return list(reader)


# oluşturulan eşleştirmeleri ve raporları CSV dosyasına kaydeder
def write_csv(file_path, columns, rows):
    # sadece outputs klasöründeki dosyalara yazıyoruz
    with file_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# önceki dataset ve task kontrollerinin başarılı olup olmadığını kontrol eder
def check_previous_steps(output_folder):
    checks = read_csv(output_folder / "dataset_consistency_checks.csv", ["check", "result"])
    # önceki kontrollerden başarısız olanları bulur
    failed = [row["check"] for row in checks if row["result"] != "pass"]
    if not checks or failed:
        raise ValueError("Dataset Processing checks are missing or failed: " + ", ".join(failed))

    # task sınıflandırmasında sorun varsa devam etmez
    issues = read_csv(output_folder / "classification_issues.csv", ["sample_id", "issue", "details"])
    if issues:
        raise ValueError("Task classification issues must be resolved first")


# aynı yazar ve oturuma ait HW1 HW2 HW3 örneklerini birlikte tutar
def group_sessions(samples):
    sessions = {}  # writer id ve session id oturumu belirler, HW görüntüleri bu oturumda tutulur
    seen_ids = set()  # tekrarlanan sample id değerlerini bulmak için

    # her görüntüyü tek tek kontrol eder
    for sample in samples:
        sample_id = sample["sample_id"]
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample ID: {sample_id}")
        seen_ids.add(sample_id)

        if sample["task_group"] != TASK_GROUP:
            continue

        try:
            number = int(sample["hw_number"])
        except ValueError as error:
            raise ValueError(f"Invalid HW number: {sample_id}") from error

        if number not in REQUIRED_HW:
            raise ValueError(f"Unexpected Fixed Task 1 sample: {sample_id}")

        # aynı writer ve session bilgisine sahip görüntüleri bir araya getirir
        key = (sample["writer_id"], sample["session_id"])
        session_samples = sessions.setdefault(key, {})
        if number in session_samples:
            raise ValueError(f"Duplicate HW{number} in session: {key}")
        session_samples[number] = sample

    # eksik oturumlardan yanlış eşleştirme oluşmasını engelliyoruz
    for key, session_samples in sessions.items():
        if set(session_samples) != REQUIRED_HW:
            raise ValueError(f"Incomplete Fixed Task 1 session: {key}")

    return sessions


# her oturumu başka bir yazarın oturumuyla eşleştirir
def match_different_writers(session_keys):
    # impostor oluşturmak için en az iki farklı yazar gerekir
    if len({writer_id for writer_id, _ in session_keys}) < 2:
        raise ValueError("At least two different writers are required")

    # oturumları karıştırıyoruz fakat sabit seed sayesinde sonuç değişmiyor
    shuffled_keys = sorted(session_keys)
    random.Random(RANDOM_SEED).shuffle(shuffled_keys)

    # listeyi kaydırarak her oturuma farklı yazar buluyoruz
    for shift in range(1, len(shuffled_keys)):
        if all(
            shuffled_keys[index][0] != shuffled_keys[(index + shift) % len(shuffled_keys)][0]
            for index in range(len(shuffled_keys))
        ):
            return {
                shuffled_keys[index]: shuffled_keys[(index + shift) % len(shuffled_keys)]
                for index in range(len(shuffled_keys))
            }

    raise ValueError("Could not match every session with a different writer")


# genuine pairlerle aynı HW düzeninde impostor pair oluşturur
def generate_impostor_pairs(output_folder):
    check_previous_steps(output_folder)

    # sınıflandırılmış el yazısı bilgilerini CSV dosyasından alır
    samples = read_csv(
        output_folder / "classified_handwriting.csv",
        ["sample_id", "writer_id", "session_id", "hw_number", "task_group", "image_path"],
    )
    # oluşturduğumuz genuine çiftleri referans olarak kullanır
    genuine_pairs = read_csv(
        output_folder / "genuine_pairs.csv",
        ["pair_id", "writer_id", "session_id", "sample_1_id", "sample_2_id",
         "hw_1", "hw_2", "task_group", "image_1_path", "image_2_path", "ground_truth", "label"],
    )

    # oturumları hazırlar ve farklı yazarlardan eşleştirme yapar
    sessions = group_sessions(samples)
    target_session_for = match_different_writers(list(sessions))
    pairs = []  # oluşturulan impostor çiftleri
    issues = []  # veri kontrol sorunlarını kaydetmek için boş liste
    used_sample_pairs = set()  # aynı iki görüntünün ikinci kez eşleşmesini engeller
    seen_genuine_ids = set()  # aynı genuine pair id değerinin tekrar kullanılmasını engeller

    # her genuine pair için aynı HW numaralarıyla farklı yazar eşleştiriyoruz
    for genuine in genuine_pairs:
        genuine_id = genuine["pair_id"]
        if genuine_id in seen_genuine_ids:
            raise ValueError(f"Duplicate genuine pair ID: {genuine_id}")
        seen_genuine_ids.add(genuine_id)

        # genuine çiftin görevini ve gerçek etiketini kontrol eder
        if (genuine["task_group"] != TASK_GROUP
                or genuine["ground_truth"] != "1"
                or genuine["label"] != "genuine"):
            raise ValueError(f"Unexpected genuine pair labels: {genuine_id}")

        source_key = (genuine["writer_id"], genuine["session_id"])
        if source_key not in sessions:
            raise ValueError(f"Genuine pair session not found: {genuine_id}")

        # genuine çiftin HW numaralarını tam sayıya çevirir
        try:
            hw_1 = int(genuine["hw_1"])
            hw_2 = int(genuine["hw_2"])
        except ValueError as error:
            raise ValueError(f"Invalid HW number in genuine pair: {genuine_id}") from error

        if hw_1 not in REQUIRED_HW or hw_2 not in REQUIRED_HW or hw_1 >= hw_2:
            raise ValueError(f"Invalid HW combination: {genuine_id}")

        first = sessions[source_key][hw_1]
        source_second = sessions[source_key][hw_2]

        # genuine CSV bilgilerini önceki metadata ile karşılaştırıyoruz
        if (genuine["sample_1_id"] != first["sample_id"]
                or genuine["sample_2_id"] != source_second["sample_id"]
                or genuine["image_1_path"] != first["image_path"]
                or genuine["image_2_path"] != source_second["image_path"]):
            raise ValueError(f"Genuine pair does not match metadata: {genuine_id}")

        # ikinci görüntüyü başka bir yazara ait oturumdan seçer
        target_key = target_session_for[source_key]
        second = sessions[target_key][hw_2]

        # impostor için iki farklı writer id olması zorunlu
        if source_key[0] == target_key[0]:
            raise ValueError(f"Same writer selected for impostor pair: {genuine_id}")

        # aynı iki görüntünün tekrar eşleşmesini engeller
        image_pair_key = tuple(sorted((first["sample_id"], second["sample_id"])))
        if image_pair_key in used_sample_pairs:
            raise ValueError(f"Duplicate impostor image pair: {genuine_id}")
        used_sample_pairs.add(image_pair_key)

        # impostor çiftinin bilgilerini listeye ekler
        pairs.append({
            "pair_id": f"I{len(pairs) + 1:06d}",
            "writer_1_id": source_key[0],
            "writer_2_id": target_key[0],
            "session_1_id": source_key[1],
            "session_2_id": target_key[1],
            "sample_1_id": first["sample_id"],
            "sample_2_id": second["sample_id"],
            "hw_1": hw_1,
            "hw_2": hw_2,
            "task_group": TASK_GROUP,
            "comparison_type": "same_text_different_writers",
            "image_1_path": first["image_path"],
            "image_2_path": second["image_path"],
            "ground_truth": 0,
            "label": "impostor",
            "reference_genuine_pair_id": genuine_id,
        })

    if not pairs:
        raise ValueError("No impostor pairs were generated")

    # genuine ve impostor sayılarını eşit tutuyoruz
    if len(pairs) != len(genuine_pairs):
        raise ValueError("Genuine and impostor pair counts do not match")

    # oluşturulan çiftlerin sayılarını ve kontrol sonuçlarını özetler
    summary = [
        {"metric": "task_group", "value": TASK_GROUP},
        {"metric": "reference_genuine_pairs", "value": len(genuine_pairs)},
        {"metric": "impostor_pairs", "value": len(pairs)},
        {"metric": "source_sessions", "value": len(target_session_for)},
        {"metric": "unique_source_writers", "value": len({row["writer_1_id"] for row in pairs})},
        {"metric": "unique_target_writers", "value": len({row["writer_2_id"] for row in pairs})},
        {"metric": "different_writer_checks", "value": sum(row["writer_1_id"] != row["writer_2_id"] for row in pairs)},
        {"metric": "issues", "value": len(issues)},
    ]

    # sadece dosya yollarını yazıyoruz, görüntüleri kopyalamıyoruz
    write_csv(output_folder / "impostor_pairs.csv", PAIR_COLUMNS, pairs)
    write_csv(output_folder / "impostor_pair_summary.csv", ["metric", "value"], summary)
    write_csv(output_folder / "impostor_pair_issues.csv", ISSUE_COLUMNS, issues)

    print("\nIMPOSTOR PAIR GENERATION COMPLETED")
    print("Task group:", TASK_GROUP)
    print("Reference genuine pairs:", len(genuine_pairs))
    print("Impostor pairs:", len(pairs))
    print("Source sessions:", len(target_session_for))
    print("Unique source writers:", len({row["writer_1_id"] for row in pairs}))
    print("Different-writer pairs verified:", sum(row["writer_1_id"] != row["writer_2_id"] for row in pairs))
    print("Issues:", len(issues))
    print("Output folder:", output_folder)
    print("Original Database files were not modified")


# dosya doğrudan çalıştırıldığında impostor pair oluşturma işlemini başlatır
def main():
    # script hangi klasörden çalıştırılırsa çalıştırılsın ana proje yolunu bulur
    project_folder = Path(__file__).resolve().parent.parent
    output_folder = project_folder / "outputs"

    try:
        generate_impostor_pairs(output_folder)
    except (FileNotFoundError, ValueError, OSError) as error:
        raise SystemExit(f"ERROR: {error}") from error


if __name__ == "__main__":
    main()
