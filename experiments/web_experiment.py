
"""LVLM-Writer - Web Experiment Runner

Runs local LVLM experiments with a selected model, prompt, and pair set.
Saves predictions, supplementary analysis, summaries and metrics.
Supports cancellation without modifying original Database files.
"""

from pathlib import Path
from datetime import datetime
import csv
import json
import random
import time

from experiments.experiment_runner import (
    MODEL_ID,
    ZERO_SHOT_PROMPT,
    PROMPT_NAME,
    PROMPT_VERSION,
    QwenWriterVerifier,
    PREDICTION_COLUMNS,
    load_pairs,
    read_csv,
    make_prediction_row,
    write_summary,
    check_pair_images,
    check_model_files,
    check_python_packages,
    find_local_model,
    get_image_path,
    get_zero_shot_prompt,
    parse_zero_shot_response,
)

from prompting.registry import get_prompt, resolve_prompt_id, export_prompt_history, FAST_PROMPT_IDS

from models.image_processing import (
    ORIGINAL_INPUT, CROPPED_INPUT, INPUT_FORMATS, read_rgb, is_uniform_image,
)

from models.lmstudio import (
    MODEL_OPTIONS,
    PROMPT_OPTIONS,
    model_metadata,
    LMStudioWriterVerifier,
    MLXPromptVerifier,
)

# Butun prompting stratejileri icin ek analiz ozellikleri.
from experiments.creativity import (
    ANALYSIS_COLUMNS,
    collect_extra_analysis,
    empty_analysis,
)


# Kullanilabilecek pair setleri.
PAIR_SET_NAMES = {
    "fixed": "Fixed Task 1",
    "cross": "Cross-Condition",
    "all": "All Available Pair Sets",
}


# Cross condition CSV dosyasinda bulunmasi gereken bilgiler.
CROSS_COLUMNS = {
    "pair_id",
    "writer_1_id",
    "writer_2_id",
    "sample_1_id",
    "sample_2_id",
    "image_1_path",
    "image_2_path",
    "ground_truth",
    "label",
}


# Eski deney kayitlari icin varsayilan seed.
# Yeni deneylerde dinamik seed kullanilir.
RANDOM_SEED = 42


# Cross condition dosyasindaki genuine ve impostor
# ciftleri okuyarak ortak formata cevirir.
def load_cross_pairs(output_folder):

    rows = read_csv(
        output_folder / "cross_condition_pairs.csv",
        CROSS_COLUMNS
    )

    genuine = []
    impostor = []
    seen_ids = set()

    for row in rows:

        pair_id = row["pair_id"]

        if not pair_id or pair_id in seen_ids:
            raise ValueError(
                "Missing or duplicate cross-condition pair ID"
            )

        seen_ids.add(pair_id)

        # Ground truth ve writer bilgilerini kontrol eder.
        truth = row["ground_truth"]
        first_writer = row["writer_1_id"]
        second_writer = row["writer_2_id"]

        if (
            truth not in ("0", "1")
            or not first_writer
            or not second_writer
        ):
            raise ValueError(
                "Invalid cross-condition pair label or writer"
            )

        expected_label = (
            "genuine" if truth == "1" else "impostor"
        )

        if (
            row["label"] != expected_label
            or (first_writer == second_writer) != (truth == "1")
        ):
            raise ValueError(
                "Cross-condition writer and label mismatch"
            )

        # Ayni goruntu iki tarafta kullanilamaz.
        if (
            not row["sample_1_id"]
            or not row["sample_2_id"]
            or row["sample_1_id"] == row["sample_2_id"]
            or not row["image_1_path"]
            or not row["image_2_path"]
            or row["image_1_path"] == row["image_2_path"]
        ):
            raise ValueError(
                "Invalid cross-condition image pair"
            )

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


# Secilen pair setine gore genuine ve impostor
# listelerini hazirlar.
def select_web_pairs(
    project_folder,
    pair_set,
    genuine_count,
    impostor_count,
    seed=RANDOM_SEED,
    input_format=ORIGINAL_INPUT,
    exclusions=None,
):

    if input_format not in INPUT_FORMATS:
        raise ValueError("Invalid input format")
    if pair_set not in PAIR_SET_NAMES:
        raise ValueError("Invalid pair set")

    if (
        genuine_count < 0
        or impostor_count < 0
        or genuine_count + impostor_count == 0
    ):
        raise ValueError(
            "At least one pair must be selected"
        )

    output_folder = project_folder / "outputs"

    genuine = []
    impostor = []

    # Fixed Task icin mevcut pair dosyalarini kullanir.
    if pair_set in ("fixed", "all"):

        genuine.extend(
            load_pairs(output_folder, "genuine")
        )

        impostor.extend(
            load_pairs(output_folder, "impostor")
        )

    # Cross Condition pairlerini ortak formata cevirir.
    if pair_set in ("cross", "all"):

        cross_genuine, cross_impostor = load_cross_pairs(
            output_folder
        )

        genuine.extend(cross_genuine)
        impostor.extend(cross_impostor)

    # Istenen sayida pair bulunup bulunmadigini kontrol eder.
    if (
        genuine_count > len(genuine)
        or impostor_count > len(impostor)
    ):
        raise ValueError(
            f"Available pairs: {len(genuine)} genuine, "
            f"{len(impostor)} impostor"
        )

    # Seed kullanilarak rastgele pair secimi yapilir.
    generator = random.Random(seed)

    generator.shuffle(genuine)
    generator.shuffle(impostor)

    if input_format == CROPPED_INPUT:
        cache = {}

        def usable(path):
            if path not in cache:
                try:
                    image = read_rgb(get_image_path(project_folder, path))
                    cache[path] = (
                        "near-uniform image" if is_uniform_image(image) else ""
                    )
                except (OSError, ValueError):
                    cache[path] = "unreadable image"
            return cache[path]

        def take_usable(candidates, count):
            chosen = []
            for pair in candidates:
                if len(chosen) == count:
                    break
                reason = usable(pair["image_1_path"]) or usable(pair["image_2_path"])
                if reason:
                    if exclusions is not None:
                        exclusions.append((pair["pair_id"], reason))
                    continue
                chosen.append(pair)
            if len(chosen) != count:
                raise ValueError("Not enough readable, non-uniform image pairs")
            return chosen

        selected = take_usable(genuine, genuine_count) + take_usable(impostor, impostor_count)
    else:
        selected = genuine[:genuine_count] + impostor[:impostor_count]

    # Genuine ve impostor pairlerin sirasini karistirir.
    generator.shuffle(selected)

    # Ayni pair ID bir deneyde birden fazla kullanilamaz.
    if len({
        pair["pair_id"]
        for pair in selected
    }) != len(selected):

        raise ValueError(
            "Duplicate pair IDs in the selected experiment"
        )

    # Goruntu dosyalarinin mevcut oldugunu kontrol eder.
    check_pair_images(
        project_folder,
        selected
    )

    return selected


# Her deney icin benzersiz klasor ve baslangic durumu olusturur.
def create_run(
    project_folder,
    pair_set,
    genuine_count,
    impostor_count,
    model_choice="qwen",
    prompt_choice="zero_shot",
    *,
    pair_set_id="",
    seed=RANDOM_SEED,
    analysis_mode="single",
    input_format=ORIGINAL_INPUT,
):

    if input_format not in INPUT_FORMATS:
        raise ValueError("Invalid input format")
    if input_format == CROPPED_INPUT and analysis_mode != "single":
        raise ValueError("Crop input requires Single pass")
    if analysis_mode not in ("single", "supplementary"):
        raise ValueError("Invalid analysis mode")

    prompt_choice = resolve_prompt_id(prompt_choice)
    metadata = model_metadata(
        model_choice,
        prompt_choice
    )

    run_id = datetime.now().strftime(
        "zero_shot_web_%Y%m%d_%H%M%S_%f"
    )

    run_folder = (
        project_folder
        / "outputs"
        / "experiments"
        / run_id
    )

    run_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    # Freeze the exact text that the model will receive in this experiment.
    # This file is created only for new runs; old runs are not changed.
    (run_folder / "prompt_used.txt").write_text(
        get_prompt(prompt_choice)["text"], encoding="utf-8"
    )

    status = {
        "run_id": run_id,
        "state": "queued",
        "pair_set": pair_set,

        # Kaydedilen pair setinin kimligi ve seed degeri.
        "pair_set_id": pair_set_id,
        "random_seed": seed,

        # Secilen model ve prompting strategy.
        "model": MODEL_OPTIONS[model_choice],
        "prompt": PROMPT_OPTIONS[prompt_choice],
        "model_choice": model_choice,
        "prompt_choice": prompt_choice,
        "analysis_mode": analysis_mode,
        "input_format": input_format,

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

    write_status(
        run_folder,
        status
    )

    return run_folder, status


# Deney durumunu guvenli sekilde JSON dosyasina yazar.
def write_status(run_folder, status):

    status_file = run_folder / "web_status.json"

    temporary_file = run_folder / "web_status.tmp"

    temporary_file.write_text(
        json.dumps(status, indent=2),
        encoding="utf-8"
    )

    temporary_file.replace(status_file)


# Deney ozetini ve kullanilan pair set bilgilerini kaydeder.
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
    analysis_mode="supplementary",
    **metadata
):

    summary_file = run_folder / "summary.csv"

    write_summary(
        summary_file,
        run_id,
        results,
        selected_count,
        seed,
        **metadata
    )

    with summary_file.open(
        "a",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "pair_set",
            pair_set
        ])

        writer.writerow([
            "pair_set_id",
            pair_set_id
        ])

        writer.writerow([
            "run_status",
            state
        ])
        writer.writerow(["analysis_mode", analysis_mode])


# Mevcut metrik hesaplama sistemini calistirir.
def verify_saved_results(run_folder):

    from experiments.verification import verify_experiment

    verify_experiment(run_folder)


# Secilen pairleri model ile karsilastirir.
# Orijinal tahmin ve ek analiz birbirinden ayri tutulur.
def execute_web_run(
    project_folder,
    run_folder,
    pairs,
    pair_set,
    cancel_event,
    update_callback,
    verifier_factory=None,
    release_mlx=None
):

    run_id = run_folder.name

    status = json.loads(
        (run_folder / "web_status.json").read_text(
            encoding="utf-8"
        )
    )

    results = []

    predictions_file = (
        run_folder / "predictions.csv"
    )

    # Deneyin gercek seed degerini kullanir.
    seed = status.get(
        "random_seed",
        RANDOM_SEED
    )

    model_choice = status.get(
        "model_choice",
        "qwen"
    )

    prompt_choice = resolve_prompt_id(status.get(
        "prompt_choice", "zero_shot"
    ))

    analysis_mode = status.get("analysis_mode", "supplementary")
    input_format = status.get("input_format", ORIGINAL_INPUT)

    # MLX modelinin tekrar yuklenmesini engeller.
    base_verifier = None

    try:

        metadata = model_metadata(
            model_choice,
            prompt_choice
        )
        if input_format not in INPUT_FORMATS:
            raise ValueError("Invalid input format")
        if input_format == CROPPED_INPUT and analysis_mode != "single":
            raise ValueError("Crop input requires Single pass")
        metadata["input_format"] = input_format

        # Verify the prompt has not been edited since the run was created.
        frozen_file = run_folder / "prompt_used.txt"
        if frozen_file.is_file() and (
            frozen_file.read_text(encoding="utf-8") != get_prompt(prompt_choice)["text"]
        ):
            raise ValueError("Prompt text changed after this experiment was queued")

        # MLX kontrolleri sadece MLX modeli secilirse yapilir.
        if model_choice == "qwen":

            if ZERO_SHOT_PROMPT != get_zero_shot_prompt():

                raise ValueError(
                    "Zero-shot prompts do not match"
                )

            missing = check_python_packages()

            if missing:

                raise RuntimeError(
                    "Missing Python packages: "
                    + ", ".join(missing)
                )

            model_folder = find_local_model()

            if not check_model_files(model_folder):

                raise RuntimeError(
                    "Local Qwen model files were not found"
                )

        status["state"] = "loading_model"

        status["message"] = (
            "Preparing selected model"
        )

        update_callback(status)

        if cancel_event.is_set():

            status["state"] = "cancelled"

        else:

            # MLX modeli secildiyse mevcut model kullanilir.
            if model_choice == "qwen":

                verifier = (
                    verifier_factory()
                    if verifier_factory is not None
                    else QwenWriterVerifier(model_folder)
                )

                # Ek analiz icin orijinal model nesnesi saklanir.
                base_verifier = verifier

                # Every strategy uses the same registered prompt and parser.
                verifier = MLXPromptVerifier(verifier, prompt_choice, input_format)

            else:

                # Release the MLX model before loading an LM Studio model.
                if release_mlx is not None:
                    release_mlx()
                verifier = LMStudioWriterVerifier(
                    metadata["model_id"],
                    prompt_choice,
                    input_format
                )

            verifier.load_model()

            status["state"] = "running"

            status["message"] = (
                "Comparing handwriting pairs"
            )

            update_callback(status)

        # Mevcut prediction sutunlari korunur.
        # Creativity icin yeni sutunlar eklenir.
        fieldnames = list(dict.fromkeys(
            list(PREDICTION_COLUMNS)
            + list(ANALYSIS_COLUMNS)
        ))

        with predictions_file.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            for pair in pairs:

                # Kullanici iptal isterse yeni pair baslatilmaz.
                if cancel_event.is_set():

                    status["state"] = "cancelled"

                    break

                start_time = time.perf_counter()

                # Ek analiz icin baslangicta bos kayit olusturulur.
                analysis_data = empty_analysis()

                try:

                    first_image = get_image_path(
                        project_folder,
                        pair["image_1_path"]
                    )

                    second_image = get_image_path(
                        project_folder,
                        pair["image_2_path"]
                    )

                    # =================================================
                    # 1. ORIGINAL VERIFICATION
                    # =================================================

                    # Secilen prompting strategy degistirilmeden
                    # orijinal model tahmini alinir.
                    model_result = verifier.verify_pair(
                        first_image,
                        second_image
                    )

                    # Modelin orijinal cevabi korunur.
                    response = model_result["raw_response"]

                    prediction = model_result["prediction"]

                    # Orijinal prediction ile ground truth karsilastirilir.
                    if prediction is None:

                        result = "unparsed"

                    elif prediction == pair["ground_truth"]:

                        result = "correct"

                    else:

                        result = "incorrect"

                    # Orijinal verification suresi ek analizden
                    # bagimsiz olarak hesaplanir.
                    verification_duration = round(
                        time.perf_counter() - start_time,
                        3
                    )

                    # Mevcut prediction kaydi korunur.
                    row = make_prediction_row(
                        run_id,
                        pair,

                        prediction=(
                            ""
                            if prediction is None
                            else prediction
                        ),

                        response=response,

                        result=result,

                        duration=verification_duration,

                        **metadata,
                    )

                except Exception as error:

                    # Orijinal verification basarisiz olursa
                    # mevcut hata kayit sistemi kullanilir.
                    row = make_prediction_row(
                        run_id,
                        pair,

                        result="error",

                        duration=round(
                            time.perf_counter() - start_time,
                            3
                        ),

                        error=(
                            f"{type(error).__name__}: {error}"
                        ),

                        **metadata,
                    )

                    analysis_data["analysis_status"] = (
                        "skipped"
                    )

                else:

                    # =================================================
                    # 2. SUPPLEMENTARY CREATIVITY ANALYSIS
                    # =================================================

                    # A complete one-pass response already contains the extra fields.
                    if prediction not in (0, 1) or cancel_event.is_set():
                        analysis_data["analysis_status"] = "skipped"
                    elif prompt_choice == "COT-ZS-002" or prompt_choice in FAST_PROMPT_IDS:
                        analysis_data["analysis_source"] = "original"
                        analysis_data["analysis_status"] = "original_response"
                        analysis_data["analysis_duration_seconds"] = 0.0
                    elif analysis_mode == "single":
                        analysis_data["analysis_status"] = "disabled"

                    else:

                        try:

                            analysis_data = collect_extra_analysis(
                                model_choice=model_choice,
                                prompt_choice=prompt_choice,
                                model_id=metadata["model_id"],
                                base_verifier=base_verifier,
                                first_image=first_image,
                                second_image=second_image,
                                original_prediction=prediction,
                            )

                        except Exception as analysis_error:

                            # Ek analiz basarisiz olsa bile
                            # orijinal prediction degismez.
                            analysis_data = empty_analysis()

                            analysis_data["analysis_status"] = (
                                "error"
                            )

                            analysis_data["analysis_error"] = (
                                f"{type(analysis_error).__name__}: "
                                f"{analysis_error}"
                            )

                # =====================================================
                # 3. SAVE VERIFICATION AND ANALYSIS
                # =====================================================

                # Yalnizca ek analiz icin ayrilan sutunlar guncellenir.
                # Prediction, raw_response ve result degismez.
                for column in ANALYSIS_COLUMNS:

                    row[column] = analysis_data.get(
                        column,
                        ""
                    )

                results.append(row)

                writer.writerow(row)

                file.flush()

                # =====================================================
                # 4. UPDATE EXPERIMENT PROGRESS
                # =====================================================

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

        # =============================================================
        # 5. COMPLETE EXPERIMENT
        # =============================================================

        if status["state"] != "cancelled":

            status["state"] = (
                "cancelled"
                if (
                    cancel_event.is_set()
                    and len(results) < len(pairs)
                )
                else "completed"
            )

        status["message"] = (
            "Experiment cancelled"
            if status["state"] == "cancelled"
            else "Experiment completed"
        )

        # Deney ozeti ve pair set bilgileri kaydedilir.
        save_run_summary(
            run_folder,
            run_id,
            results,
            len(pairs),
            seed,
            pair_set,
            status["state"],

            pair_set_id=status.get(
                "pair_set_id",
                ""
            ),
            analysis_mode=analysis_mode,

            **metadata
        )

        # Accuracy, FAR ve FRR orijinal tahminler
        # kullanilarak hesaplanir.
        verify_saved_results(run_folder)

        # Update the prompt/experiment tracking CSV for Excel.
        try:
            from excel_reports.excel_manager import export_prompt_history_excel
            export_prompt_history_excel(project_folder)
        except (OSError, ValueError) as history_error:
            print("Prompt history export warning:", history_error)

        update_callback(status)

    except Exception:

        status["state"] = "failed"

        status["message"] = (
            "Experiment failed. "
            "Check the Flask terminal output."
        )

        update_callback(status)

        raise


# Deney durumunu okuyarak web arayuzune geri dondurur.
def read_run_status(project_folder, run_id):

    run_folder = (
        project_folder
        / "outputs"
        / "experiments"
        / run_id
    )

    status_file = run_folder / "web_status.json"

    if not status_file.is_file():

        raise FileNotFoundError(
            "Experiment status not found"
        )

    return json.loads(
        status_file.read_text(
            encoding="utf-8"
        )
    )
