"""LVLM-Writer - Web Experiment Runner

Runs local Qwen experiments with a selected model, prompt, and pair set.
Saves predictions, summaries, and verification metrics in a new run folder.
Supports cancellation between image pairs without modifying Database files.
"""

from pathlib import Path  # deney klasorlerini ve dosya yollarini bulmak icin
from datetime import datetime  # her deney icin farkli bir run id olusturmak icin
import csv  # pair ve tahmin dosyalarini okumak ve yazmak icin
import json  # deney durumunu web arayuzune kaydetmek icin
import random  # secilen pairleri sabit seed ile karistirmak icin
import time  # her tahminin suresini olcmek icin

from experiments.experiment_runner import (
    MODEL_ID, ZERO_SHOT_PROMPT, PROMPT_NAME, PROMPT_VERSION,
    QwenWriterVerifier, PREDICTION_COLUMNS, load_pairs,
    read_csv, make_prediction_row, write_summary, check_pair_images,
    check_model_files, check_python_packages, find_local_model, get_image_path,
    get_zero_shot_prompt, parse_zero_shot_response,
)


# Yeni model ve prompting seçenekleri ayrı modülden alınır.
from models.lmstudio import (
    MODEL_OPTIONS, PROMPT_OPTIONS, model_metadata,
    LMStudioWriterVerifier, MLXCoTVerifier,
)


# UI-1 de bulunan pair setlerini bu ekranda da kullaniriz
PAIR_SET_NAMES = {
    "fixed": "Fixed Task 1",
    "cross": "Cross-Condition",
    "all": "All Available Pair Sets",
}

# cross condition csv dosyasinda bulunmasi gereken bilgiler
CROSS_COLUMNS = {
    "pair_id", "writer_1_id", "writer_2_id", "sample_1_id", "sample_2_id",
    "image_1_path", "image_2_path", "ground_truth", "label",
}

# Eski deneyler için varsayılan seed değeri korunur.
# Yeni web deneylerinde otomatik olarak farklı seed üretilir.
RANDOM_SEED = 42


# cross condition dosyasindaki genuine ve impostor ciftleri okur
# sutunlari experiment runnerin kullandigi ortak formata cevirir
def load_cross_pairs(output_folder):
    rows = read_csv(
        output_folder / "cross_condition_pairs.csv",
        CROSS_COLUMNS
    )

    genuine = []  # ayni yazara ait cross condition ciftleri
    impostor = []  # farkli yazarlara ait cross condition ciftleri
    seen_ids = set()  # ayni pair id degerinin tekrarlanmasini engeller

    for row in rows:
        pair_id = row["pair_id"]

        if not pair_id or pair_id in seen_ids:
            raise ValueError("Missing or duplicate cross-condition pair ID")

        seen_ids.add(pair_id)

        # gerçek etiket ile yazar bilgileri birbiriyle uyusmali
        truth = row["ground_truth"]
        first_writer = row["writer_1_id"]
        second_writer = row["writer_2_id"]

        if truth not in ("0", "1") or not first_writer or not second_writer:
            raise ValueError("Invalid cross-condition pair label or writer")

        expected_label = "genuine" if truth == "1" else "impostor"

        if row["label"] != expected_label or (first_writer == second_writer) != (truth == "1"):
            raise ValueError("Cross-condition writer and label mismatch")

        # ayni goruntu iki tarafta kullanilamaz
        if (
            not row["sample_1_id"]
            or not row["sample_2_id"]
            or row["sample_1_id"] == row["sample_2_id"]
            or not row["image_1_path"]
            or not row["image_2_path"]
            or row["image_1_path"] == row["image_2_path"]
        ):
            raise ValueError("Invalid cross-condition image pair")

        pair = {
            "pair_id": pair_id,
            "pair_type": expected_label,
            "writer_1_id": first_writer,
            "writer_2_id": second_writer,
            "sample_1_id": row["sample_1_id"],
            "sample_2_id": row["sample_2_id"],
            "image_1_path": row["image_1_path"],
            "image_2_path": row["image_2_path"],
            "ground_truth": int(truth),
        }

        if truth == "1":
            genuine.append(pair)
        else:
            impostor.append(pair)

    return genuine, impostor


# secilen pair setine gore genuine ve impostor listelerini hazirlar
def select_web_pairs(
    project_folder,
    pair_set,
    genuine_count,
    impostor_count,
    seed=RANDOM_SEED
):
    if pair_set not in PAIR_SET_NAMES:
        raise ValueError("Invalid pair set")

    if genuine_count < 0 or impostor_count < 0 or genuine_count + impostor_count == 0:
        raise ValueError("At least one pair must be selected")

    output_folder = project_folder / "outputs"

    genuine = []  # deneye uygun genuine pair listesi
    impostor = []  # deneye uygun impostor pair listesi

    # fixed task icin daha once yazdigimiz mevcut fonksiyonlari kullaniyoruz
    if pair_set in ("fixed", "all"):
        genuine.extend(load_pairs(output_folder, "genuine"))
        impostor.extend(load_pairs(output_folder, "impostor"))

    # cross condition icin farkli sutun yapisini ortak formata ceviriyoruz
    if pair_set in ("cross", "all"):
        cross_genuine, cross_impostor = load_cross_pairs(output_folder)

        genuine.extend(cross_genuine)
        impostor.extend(cross_impostor)

    # bulunmayan sayida pair istenirse modeli calistirmiyoruz
    if genuine_count > len(genuine) or impostor_count > len(impostor):
        raise ValueError(
            f"Available pairs: {len(genuine)} genuine, {len(impostor)} impostor"
        )

    # ayni deney ayarlarinda ayni pairler secilebilsin diye seed kullaniyoruz
    generator = random.Random(seed)

    generator.shuffle(genuine)
    generator.shuffle(impostor)

    selected = genuine[:genuine_count] + impostor[:impostor_count]

    generator.shuffle(selected)

    # pair id degerlerinin ayni deneyde tekrarlanmadigini kontrol eder
    if len({pair["pair_id"] for pair in selected}) != len(selected):
        raise ValueError("Duplicate pair IDs in the selected experiment")

    # goruntu yollari var olmadan qwen yuklemesini baslatmayiz
    check_pair_images(project_folder, selected)

    return selected


# her yeni deneye benzersiz klasor adi ve baslangic durumu olusturur
def create_run(
    project_folder,
    pair_set,
    genuine_count,
    impostor_count,
    model_choice="qwen",
    prompt_choice="zero_shot",
    *,
    pair_set_id="",
    seed=RANDOM_SEED
):
    # Eski çağrılar aynı MLX modelini ve standart zero-shot promptunu kullanmaya devam eder.
    metadata = model_metadata(model_choice, prompt_choice)

    run_id = datetime.now().strftime("zero_shot_web_%Y%m%d_%H%M%S_%f")

    run_folder = project_folder / "outputs" / "experiments" / run_id

    run_folder.mkdir(parents=True, exist_ok=False)

    status = {
        "run_id": run_id,
        "state": "queued",
        "pair_set": pair_set,

        # Seçilen çift grubunun kimliği ve gerçek seed değeri deneyle birlikte saklanır.
        "pair_set_id": pair_set_id,
        "random_seed": seed,

        # Seçilen model ve prompt hem arayüzde hem deney kayıtlarında doğru görünür.
        "model": MODEL_OPTIONS[model_choice],
        "prompt": PROMPT_OPTIONS[prompt_choice],
        "model_choice": model_choice,
        "prompt_choice": prompt_choice,
        **metadata,

        "genuine_pairs": genuine_count,
        "impostor_pairs": impostor_count,
        "total_pairs": genuine_count + impostor_count,
        "completed_pairs": 0,
        "correct_predictions": 0,
        "incorrect_predictions": 0,
        "unparsed_predictions": 0,
        "errors": 0,
        "message": "Experiment queued",
    }

    write_status(run_folder, status)

    return run_folder, status


# deney durumunu once gecici dosyaya yazip sonra asil dosyaya tasir
# boylece tarayici yarim yazilmis json dosyasi okumaz
def write_status(run_folder, status):
    status_file = run_folder / "web_status.json"
    temporary_file = run_folder / "web_status.tmp"

    temporary_file.write_text(
        json.dumps(status, indent=2),
        encoding="utf-8"
    )

    temporary_file.replace(status_file)


# kullanilan pair setini ve bitis durumunu ozet dosyasina ekler
def save_run_summary(
    run_folder,
    run_id,
    results,
    selected_count,
    seed,
    pair_set,
    state,
    *,
    pair_set_id="",
    **metadata
):
    summary_file = run_folder / "summary.csv"

    # Model ve prompt bilgileri mevcut Excel raporunun okuduğu CSV sütunlarına yazılır.
    write_summary(
        summary_file,
        run_id,
        results,
        selected_count,
        seed,
        **metadata
    )

    with summary_file.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)

        writer.writerow(["pair_set", pair_set])

        # Mevcut metric/value CSV yapısını değiştirmeden set kimliğini ekler.
        writer.writerow(["pair_set_id", pair_set_id])

        writer.writerow(["run_status", state])


# kaydedilen tahminlerin FAR FRR ve accuracy degerlerini hesaplar
# rapor icin daha once calisan verification dosyamizi kullanir
def verify_saved_results(run_folder):
    from experiments.verification import verify_experiment

    verify_experiment(run_folder)


# secilen pairleri qwen ile tek tek karsilastirir ve ilerlemeyi kaydeder
# iptal istenirse mevcut tahminden sonra donguyu durdurur
def execute_web_run(
    project_folder,
    run_folder,
    pairs,
    pair_set,
    cancel_event,
    update_callback,
    verifier_factory=None
):
    run_id = run_folder.name

    status = json.loads(
        (run_folder / "web_status.json").read_text(encoding="utf-8")
    )

    results = []  # tamamlanan her pairin tahmin kaydini tutar

    predictions_file = run_folder / "predictions.csv"

    # Deneyin gerçek seed değerini okur; eski kayıtlar için 42 varsayılandır.
    seed = status.get("random_seed", RANDOM_SEED)

    # Eski deney kayıtlarıyla uyumlu varsayılan değerler.
    model_choice = status.get("model_choice", "qwen")
    prompt_choice = status.get("prompt_choice", "zero_shot")

    try:
        metadata = model_metadata(model_choice, prompt_choice)

        # Mevcut MLX kontrolleri yalnızca MLX modeli seçildiğinde çalışır.
        if model_choice == "qwen":

            # model ve prompting dosyalarinin ayni zero-shot sorusunu kullandigini kontrol eder
            if ZERO_SHOT_PROMPT != get_zero_shot_prompt():
                raise ValueError("Zero-shot prompts do not match")

            # paketler eksikse deneyi baslatmayiz
            missing = check_python_packages()

            if missing:
                raise RuntimeError(
                    "Missing Python packages: " + ", ".join(missing)
                )

            # mevcut yerel qwen dosyalarini bulur ve modeli bir kez yukler
            model_folder = find_local_model()

            if not check_model_files(model_folder):
                raise RuntimeError("Local Qwen model files were not found")

        status["state"] = "loading_model"
        status["message"] = "Preparing selected model"

        update_callback(status)

        if cancel_event.is_set():
            status["state"] = "cancelled"

        else:
            if model_choice == "qwen":

                # User Portal modeli yuklemisse tekrar ikinci kopyasini olusturmuyoruz
                verifier = (
                    verifier_factory()
                    if verifier_factory is not None
                    else QwenWriterVerifier(model_folder)
                )

                # Seçilen CoT stratejisini mevcut MLX modeline bağlar.
                if prompt_choice != "zero_shot":
                    verifier = MLXCoTVerifier(
                        verifier,
                        prompt_choice
                    )

            else:

                # Windows'ta MLX yerine mevcut LM Studio modelini kullanıyoruz.
                verifier = LMStudioWriterVerifier(
                    metadata["model_id"],
                    prompt_choice
                )

            verifier.load_model()

            status["state"] = "running"
            status["message"] = "Comparing handwriting pairs"

            update_callback(status)

        # deney dosyasinda her tamamlanan pairi aninda kaydeder
        with predictions_file.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=PREDICTION_COLUMNS
            )

            writer.writeheader()

            for pair in pairs:

                # iptal istegi mevcut tahmin bittikten sonra uygulanir
                if cancel_event.is_set():
                    status["state"] = "cancelled"
                    break

                start_time = time.perf_counter()

                try:
                    first_image = get_image_path(
                        project_folder,
                        pair["image_1_path"]
                    )

                    second_image = get_image_path(
                        project_folder,
                        pair["image_2_path"]
                    )

                    model_result = verifier.verify_pair(
                        first_image,
                        second_image
                    )

                    response = model_result["raw_response"]

                    # Eski MLX zero-shot parserı aynen kalır;
                    # yeni adaptörler kendi sonucunu döndürür.
                    if model_choice == "qwen" and prompt_choice == "zero_shot":
                        prediction = parse_zero_shot_response(response)
                    else:
                        prediction = model_result["prediction"]

                    if prediction is None:
                        result = "unparsed"

                    elif prediction == pair["ground_truth"]:
                        result = "correct"

                    else:
                        result = "incorrect"

                    row = make_prediction_row(
                        run_id,
                        pair,
                        prediction="" if prediction is None else prediction,
                        response=response,
                        result=result,
                        duration=round(
                            time.perf_counter() - start_time,
                            3
                        ),
                        **metadata,
                    )

                except Exception as error:

                    # hata alan ciftin kaydini tutup siradaki cifte devam eder
                    row = make_prediction_row(
                        run_id,
                        pair,
                        result="error",
                        duration=round(
                            time.perf_counter() - start_time,
                            3
                        ),
                        error=f"{type(error).__name__}: {error}",
                        **metadata,
                    )

                results.append(row)
                writer.writerow(row)
                file.flush()

                # sadece sayilari gunceller goruntu yollarini tarayiciya gondermez
                status["completed_pairs"] = len(results)

                status["correct_predictions"] += int(
                    row["result"] == "correct"
                )

                status["incorrect_predictions"] += int(
                    row["result"] == "incorrect"
                )

                status["unparsed_predictions"] += int(
                    row["result"] == "unparsed"
                )

                status["errors"] += int(
                    row["result"] == "error"
                )

                status["state"] = (
                    "cancel_requested"
                    if cancel_event.is_set()
                    else "running"
                )

                status["message"] = (
                    "Cancellation requested"
                    if cancel_event.is_set()
                    else "Comparing handwriting pairs"
                )

                update_callback(status)

        # butun ciftler bitti mi yoksa kullanici iptal mi istedi kontrol eder
        if status["state"] != "cancelled":
            status["state"] = (
                "cancelled"
                if cancel_event.is_set() and len(results) < len(pairs)
                else "completed"
            )

        status["message"] = (
            "Experiment cancelled"
            if status["state"] == "cancelled"
            else "Experiment completed"
        )

        # biten veya iptal edilen deneyin sonuclarini kalici olarak kaydeder
        save_run_summary(
            run_folder,
            run_id,
            results,
            len(pairs),
            seed,
            pair_set,
            status["state"],
            pair_set_id=status.get("pair_set_id", ""),
            **metadata
        )

        verify_saved_results(run_folder)

        update_callback(status)

    except Exception:

        # ayrintili hata terminalde gorulur tarayiciya gizli dosya yollari verilmez
        status["state"] = "failed"
        status["message"] = "Experiment failed. Check the Flask terminal output."

        update_callback(status)

        raise


# deney klasorundeki sadece durum bilgisini okuyarak arayuze geri verir
def read_run_status(project_folder, run_id):
    run_folder = project_folder / "outputs" / "experiments" / run_id

    status_file = run_folder / "web_status.json"

    if not status_file.is_file():
        raise FileNotFoundError("Experiment status not found")

    return json.loads(
        status_file.read_text(encoding="utf-8")
    )