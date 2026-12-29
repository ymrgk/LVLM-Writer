"""LVLM-Writer - Zero-Shot Experiment Runner

Runs genuine and impostor handwriting pairs with the local Qwen model.
Uses the existing pair CSV files and stores each run in a separate folder.
Does not modify the original Database images.

Check selected pairs without running Qwen:
    python experiments/experiment_runner.py --dry-run

Run 2 genuine and 2 impostor pairs:
    HF_HUB_OFFLINE=1 python experiments/experiment_runner.py --genuine 2 --impostor 2
"""

from pathlib import Path  # proje ve goruntu dosyalarinin yollarini bulmak icin
import argparse  # terminalden pair sayisini ve test seceneklerini okumak icin
import csv  # pair dosyalarini okumak ve deney sonuclarini kaydetmek icin
from datetime import datetime  # her deney icin farkli bir klasor adi olusturmak icin
import random  # ayni seed ile ayni pair secimini yapmak icin
import sys  # diger proje klasorlerindeki python dosyalarini kullanmak icin
import time  # her goruntu karsilastirmasinin suresini olcmek icin


# dosya experiments klasorunde oldugu icin ana proje klasorunu buluyoruz
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_FOLDER))

# daha once calisan qwen dosyasindaki model sinifini kullaniyoruz
from models.qwen import (
    MODEL_ID, ZERO_SHOT_PROMPT, QwenWriterVerifier,
    check_model_files, check_python_packages, find_local_model, get_image_path,
)

# zero-shot promptunu ve model cevaplarini ayri prompting dosyasindan aliyoruz
from prompting.zero_shot import (
    PROMPT_NAME, PROMPT_VERSION, get_zero_shot_prompt,
    parse_zero_shot_response,
)
from prompting.registry import prompt_metadata, get_prompt


# her calistirmada ayni pairleri secebilmek icin sabit seed kullaniyoruz
RANDOM_SEED = 42

# genuine ve impostor dosyalarinda bulunmasi gereken ortak sutunlar
COMMON_COLUMNS = {
    "pair_id", "sample_1_id", "sample_2_id", "image_1_path",
    "image_2_path", "ground_truth", "label",
}

# her model tahmini icin kaydedecegimiz bilgiler
# ground_truth: gercek etiket, prediction: modelin tahmini
# raw_response: modelin verdigi orijinal cevap
# result: correct, incorrect, unparsed veya error
PREDICTION_COLUMNS = [
    "run_id", "pair_id", "pair_type", "model_id", "prompt_name", "prompt_version",
    "prompt_id", "prompt_technique", "prompt_label", "prompt_sha256", "input_format",
    "writer_1_id", "writer_2_id", "sample_1_id", "sample_2_id",
    "image_1_path", "image_2_path", "ground_truth", "prediction",
    "raw_response", "result", "duration_seconds", "error",
]


# csv dosyasini okur ve gerekli sutunlarin bulunup bulunmadigini kontrol eder
def read_csv(file_path, required_columns):
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing pair file: {file_path}")

    with file_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(required_columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {file_path.name}: {', '.join(sorted(missing))}")
        return list(reader)


# pair kayitlarini kontrol eder ve yazar bilgilerini ayni formata cevirir
def load_pairs(output_folder, pair_type):
    if pair_type == "genuine":
        file_path = output_folder / "genuine_pairs.csv"
        extra_columns = {"writer_id"}
        expected_truth = "1"
    else:
        file_path = output_folder / "impostor_pairs.csv"
        extra_columns = {"writer_1_id", "writer_2_id"}
        expected_truth = "0"

    rows = read_csv(file_path, COMMON_COLUMNS | extra_columns)
    pairs = []  # modelin kullanacagi kontrol edilmis goruntu ciftleri
    seen_ids = set()  # ayni pair id degerini iki kez kullanmamak icin

    for row in rows:
        pair_id = row["pair_id"]
        if pair_id in seen_ids:
            raise ValueError(f"Duplicate pair ID in {file_path.name}: {pair_id}")
        seen_ids.add(pair_id)

        # ground truth ve genuine impostor etiketleri uyumlu olmali
        if row["ground_truth"] != expected_truth or row["label"] != pair_type:
            raise ValueError(f"Pair label mismatch: {pair_id}")

        # genuine icin ayni yazar, impostor icin iki farkli yazar kullanilir
        writer_1 = row["writer_id"] if pair_type == "genuine" else row["writer_1_id"]
        writer_2 = row["writer_id"] if pair_type == "genuine" else row["writer_2_id"]

        if not writer_1 or not writer_2 or (pair_type == "impostor" and writer_1 == writer_2):
            raise ValueError(f"Invalid writer IDs: {pair_id}")

        # iki farkli goruntu olmadan karsilastirma yapmiyoruz
        if (row["sample_1_id"] == row["sample_2_id"]
                or row["image_1_path"] == row["image_2_path"]):
            raise ValueError(f"Pair contains the same image twice: {pair_id}")

        pairs.append({
            "pair_id": pair_id,
            "pair_type": pair_type,
            "writer_1_id": writer_1,
            "writer_2_id": writer_2,
            "sample_1_id": row["sample_1_id"],
            "sample_2_id": row["sample_2_id"],
            "image_1_path": row["image_1_path"],
            "image_2_path": row["image_2_path"],
            "ground_truth": int(expected_truth),
        })

    return pairs


# istenen sayida genuine ve impostor pair secer
def select_pairs(output_folder, genuine_count, impostor_count, seed):
    genuine_pairs = load_pairs(output_folder, "genuine")
    impostor_pairs = load_pairs(output_folder, "impostor")

    # istenen sayi dosyada bulunandan fazlaysa deney baslamaz
    if genuine_count > len(genuine_pairs) or impostor_count > len(impostor_pairs):
        raise ValueError(
            f"Not enough pairs: genuine={len(genuine_pairs)}, impostor={len(impostor_pairs)}"
        )

    # seed sayesinde ayni girdilerle ayni ciftleri seceriz
    random_generator = random.Random(seed)
    random_generator.shuffle(genuine_pairs)
    random_generator.shuffle(impostor_pairs)
    selected = genuine_pairs[:genuine_count] + impostor_pairs[:impostor_count]
    random_generator.shuffle(selected)  # genuine ve impostor ciftlerini karistirir

    return selected


# secilen pairlerin goruntu yollari gercekten Database icinde mi diye kontrol eder
def check_pair_images(project_folder, pairs):
    for pair in pairs:
        get_image_path(project_folder, pair["image_1_path"])
        get_image_path(project_folder, pair["image_2_path"])


# modelin sonucunu kaydetmek icin tek bir csv satiri hazirlar
# Web deneylerinde seçilen model, prompt ve prompt sürümü parametre olarak alınır.
# Terminal deneylerinde mevcut varsayılan model ve prompt kullanılmaya devam eder.
def make_prediction_row(
    run_id,
    pair,
    prediction="",
    response="",
    result="",
    duration="",
    error="",
    *,
    model_id=MODEL_ID,
    prompt_name=PROMPT_NAME,
    prompt_version=PROMPT_VERSION,
    prompt_id="DIR-ZS-001",
    prompt_technique="Direct Zero-shot",
    prompt_label="Standard Zero-shot",
    prompt_sha256="",
    input_format="two_images",
):
    return {
        "run_id": run_id,
        "pair_id": pair["pair_id"],
        "pair_type": pair["pair_type"],
        "model_id": model_id,
        "prompt_name": prompt_name,
        "prompt_version": prompt_version,
        "prompt_id": prompt_id,
        "prompt_technique": prompt_technique,
        "prompt_label": prompt_label,
        "prompt_sha256": prompt_sha256,
        "input_format": input_format,
        "writer_1_id": pair["writer_1_id"],
        "writer_2_id": pair["writer_2_id"],
        "sample_1_id": pair["sample_1_id"],
        "sample_2_id": pair["sample_2_id"],
        "image_1_path": pair["image_1_path"],
        "image_2_path": pair["image_2_path"],
        "ground_truth": pair["ground_truth"],
        "prediction": prediction,
        "raw_response": response,
        "result": result,
        "duration_seconds": duration,
        "error": error,
    }


# deney bittiginde kisa bir ozet csv dosyasi olusturur
# Deneyde gerçekten kullanılan model ve prompt bilgilerini özet dosyasına yazar.
# Mevcut CSV ve Excel sütun yapısı değiştirilmez.
def write_summary(
    file_path,
    run_id,
    rows,
    selected_count,
    seed,
    *,
    model_id=MODEL_ID,
    prompt_name=PROMPT_NAME,
    prompt_version=PROMPT_VERSION,
    prompt_id="DIR-ZS-001",
    prompt_technique="Direct Zero-shot",
    prompt_label="Standard Zero-shot",
    prompt_sha256="",
    input_format="two_images",
):
    correct = sum(row["result"] == "correct" for row in rows)
    incorrect = sum(row["result"] == "incorrect" for row in rows)
    unparsed = sum(row["result"] == "unparsed" for row in rows)
    errors = sum(row["result"] == "error" for row in rows)
    parsed_count = correct + incorrect  # sayisal tahmin olusturulan cift sayisi

    # bu oran yalnizca ilk sistem testini anlamak icindir
    parsed_accuracy = round(correct / parsed_count, 4) if parsed_count else ""

    metrics = [
        ("run_id", run_id),
        ("model_id", model_id),
        ("prompt_name", prompt_name),
        ("prompt_version", prompt_version),
        ("prompt_id", prompt_id),
        ("prompt_technique", prompt_technique),
        ("prompt_label", prompt_label),
        ("prompt_sha256", prompt_sha256),
        ("input_format", input_format),
        ("random_seed", seed),
        ("selected_pairs", selected_count),
        ("completed_pairs", len(rows)),
        ("genuine_pairs", sum(row["pair_type"] == "genuine" for row in rows)),
        ("impostor_pairs", sum(row["pair_type"] == "impostor" for row in rows)),
        ("correct_predictions", correct),
        ("incorrect_predictions", incorrect),
        ("unparsed_predictions", unparsed),
        ("errors", errors),
        ("parsed_accuracy_pilot_only", parsed_accuracy),
    ]

    # sadece deney klasorunde yeni ozet dosyasini olusturur
    with file_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        writer.writerows(metrics)

    return correct, incorrect, unparsed, errors


# secilen goruntu ciftlerini qwen ile sirasiyla test eder
def run_experiment(project_folder, genuine_count, impostor_count, seed, dry_run=False):
    output_folder = project_folder / "outputs"
    selected_pairs = select_pairs(output_folder, genuine_count, impostor_count, seed)
    check_pair_images(project_folder, selected_pairs)

    # qwen ve prompting dosyalarindaki zero-shot sorusu ayni olmali
    if ZERO_SHOT_PROMPT != get_zero_shot_prompt():
        raise ValueError("Zero-shot prompts in qwen.py and zero_shot.py do not match")

    print("\nZERO-SHOT EXPERIMENT")
    print("Selected genuine pairs:", genuine_count)
    print("Selected impostor pairs:", impostor_count)
    print("Random seed:", seed)

    # dry-run sadece pairleri kontrol eder, modeli yuklemez ve csv yazmaz
    if dry_run:
        for pair in selected_pairs:
            print("Checked pair:", pair["pair_id"], pair["pair_type"])
        print("DRY RUN COMPLETED")
        print("Original Database files were not modified")
        return

    # model eksikse deney dosyalari olusturmadan hata verir
    missing_packages = check_python_packages()
    if missing_packages:
        raise RuntimeError("Missing Python packages: " + ", ".join(missing_packages))

    model_folder = find_local_model()
    if not check_model_files(model_folder):
        raise RuntimeError("Local Qwen model files are missing or incomplete")

    # modeli yalnizca bir kez yukluyoruz, her pair icin yeniden yuklemiyoruz
    verifier = QwenWriterVerifier(model_folder)
    verifier.load_model()

    # her deney yeni klasore yazilir, onceki deney sonuclari korunur
    run_id = datetime.now().strftime("zero_shot_%Y%m%d_%H%M%S_%f")
    run_folder = output_folder / "experiments" / run_id
    run_folder.mkdir(parents=True, exist_ok=False)
    prompt_info = prompt_metadata("DIR-ZS-001")
    (run_folder / "prompt_used.txt").write_text(
        get_prompt("DIR-ZS-001")["text"], encoding="utf-8"
    )
    predictions_file = run_folder / "predictions.csv"
    results = []  # deney boyunca olusturulan tahmin satirlari

    # modelin her tahminini aninda csv dosyasina kaydeder
    with predictions_file.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()

        for index, pair in enumerate(selected_pairs, start=1):
            start_time = time.perf_counter()

            try:
                # csv yollarini orijinal Database icindeki tam dosya yoluna cevirir
                first_image = get_image_path(project_folder, pair["image_1_path"])
                second_image = get_image_path(project_folder, pair["image_2_path"])

                # test ciftinin ground truth bilgisi modele gonderilmez
                model_result = verifier.verify_pair(first_image, second_image)
                response = model_result["raw_response"]
                prediction = parse_zero_shot_response(response)

                # model cevabi SAME veya DIFFERENT degilse unparsed olarak tutar
                if prediction is None:
                    result = "unparsed"
                elif prediction == pair["ground_truth"]:
                    result = "correct"
                else:
                    result = "incorrect"

                duration = round(time.perf_counter() - start_time, 3)

                row = make_prediction_row(
                    run_id,
                    pair,
                    prediction="" if prediction is None else prediction,
                    response=response,
                    result=result,
                    duration=duration,
                    **prompt_info,
                )

            except Exception as error:
                # hata alan pairi kaydeder ve diger pairlere devam eder
                duration = round(time.perf_counter() - start_time, 3)

                row = make_prediction_row(
                    run_id,
                    pair,
                    result="error",
                    duration=duration,
                    error=f"{type(error).__name__}: {error}",
                    **prompt_info,
                )

            results.append(row)
            writer.writerow(row)
            file.flush()  # program erken kapanirsa onceki sonuclar dosyada kalir
            print(f"Pair {index}/{len(selected_pairs)}: {pair['pair_id']} -> {row['result']}")

    # bazi tahminler hatali olsa bile sayilari ozet dosyasina kaydeder
    summary_file = run_folder / "summary.csv"

    correct, incorrect, unparsed, errors = write_summary(
        summary_file,
        run_id,
        results,
        len(selected_pairs),
        seed,
        **prompt_info,
    )

    print("\nZERO-SHOT EXPERIMENT COMPLETED")
    print("Completed pairs:", len(results))
    print("Correct predictions:", correct)
    print("Incorrect predictions:", incorrect)
    print("Unparsed predictions:", unparsed)
    print("Errors:", errors)
    print("Output folder:", run_folder)
    print("Original Database files were not modified")


# terminalde deney sayisini ve sadece kontrol yapma secenegini belirler
def main():
    parser = argparse.ArgumentParser(description="LVLM-Writer Zero-Shot Experiment Runner")
    parser.add_argument("--genuine", type=int, default=2, help="Number of genuine pairs")
    parser.add_argument("--impostor", type=int, default=2, help="Number of impostor pairs")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random pair selection seed")
    parser.add_argument("--dry-run", action="store_true", help="Check selected pairs without Qwen")

    args = parser.parse_args()

    # sifir veya negatif pair sayilariyla deney baslatmiyoruz
    if args.genuine < 0 or args.impostor < 0 or args.genuine + args.impostor == 0:
        parser.error("Select at least one pair and use non-negative pair counts")

    try:
        run_experiment(
            PROJECT_FOLDER,
            args.genuine,
            args.impostor,
            args.seed,
            args.dry_run
        )

    except (FileNotFoundError, ValueError, RuntimeError, ImportError, OSError) as error:
        raise SystemExit(f"ERROR: {error}") from error


if __name__ == "__main__":
    main()