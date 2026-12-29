"""LVLM-Writer - Researcher Experiment Controls

Connects the local Researcher Portal to verification experiments.
Starts experiments without blocking the page and supports cancellation.
Reads only experiment status; original Database images are not exposed.
"""

from pathlib import Path  # proje ve experiment klasorlerini bulmak icin
from threading import Event, Lock, Thread  # deney calisirken web sayfasini acik tutmak icin
import csv
import hmac  # CSRF form tokenini güvenli şekilde karşılaştırmak için
import re  # kullanicidan gelen run id degerini kontrol etmek icin

from flask import Blueprint, abort, current_app, jsonify, redirect, render_template, request, session, url_for

from experiments.web_experiment import (
    PAIR_SET_NAMES, RANDOM_SEED, create_run, execute_web_run,
    read_run_status, select_web_pairs, write_status,
)


# mevcut app.py dosyasi ana proje klasorunde bulunuyor
PROJECT_FOLDER = Path(__file__).resolve().parent.parent

# Desteklenen modeller ve prompting stratejileri ortak modülden alınır.
from models.lmstudio import MODEL_OPTIONS, PROMPT_OPTIONS
from models.image_processing import ORIGINAL_INPUT, CROPPED_INPUT, INPUT_FORMATS
from prompting.registry import LEGACY_IDS, resolve_prompt_id, get_prompt_groups

# Yeni set oluşturma ve kayıtlı setleri tekrar kullanma işlemleri.
from experiments.pair_sets import (
    new_seed,
    save_pair_set,
    load_pair_set,
    list_pair_sets,
    import_legacy_set,
)


# kullanicinin gonderebilecegi run id bicimini belirler
RUN_ID_PATTERN = re.compile(r"^zero_shot_web_[0-9]{8}_[0-9]{6}_[0-9]{6}$")

# bu blueprint sadece researcher sayfalarinda kullanilir
experiment_blueprint = Blueprint("experiment", __name__)

# hem model hem dataset islemleri ayni anda calismamali
model_lock = None
processing_lock = None
verifier_factory = None
release_mlx_model = None

# tek bir web deneyi calisirken thread ve iptal bilgilerini tutar
active_job = None
job_lock = Lock()


# ana Flask uygulamasindaki mevcut kilitleri bu modulle paylasir
def configure_experiment(model_guard, processing_guard, shared_verifier, release_mlx=None):
    global model_lock, processing_lock, verifier_factory, release_mlx_model

    model_lock = model_guard
    processing_lock = processing_guard
    verifier_factory = shared_verifier
    release_mlx_model = release_mlx


# Hesap veya şifre gerekmez; form işlemlerinde CSRF kontrolü devam eder.
# deney baslatma ve iptal formlarinin oturumdan geldigini kontrol eder
def require_form_token():
    expected = session.get("csrf_token", "")
    submitted = request.form.get("csrf_token", "")

    if not expected or not hmac.compare_digest(expected, submitted):
        abort(400, description="Invalid form token")


# modelin calisabilecegi bir experiment id kabul eder
def valid_run_id(run_id):
    return bool(RUN_ID_PATTERN.fullmatch(run_id or ""))


# formdan gelen pair sayilarini tam sayiya cevirir ve kontrol eder
def parse_count(form_name):
    raw_value = request.form.get(form_name, "")

    if not raw_value.isdigit() or len(raw_value) > 5:
        raise ValueError("Pair counts must be non-negative whole numbers")

    return int(raw_value)


# kullaniciya dosya yolu veya gizli hata ayrintisi vermeden formu tekrar gosterir
def render_experiment(
    error=None,
    run_id=None,
    status=None,
    status_code=200
):
    # Görüntü yollarını değil, yalnızca setlerin özet bilgilerini arayüze gönderir.
    saved_sets, legacy_sets = list_pair_sets(PROJECT_FOLDER)

    return render_template(
        "researcher_experiment.html",
        page_title="Experiment Configuration and Run",
        model_options=MODEL_OPTIONS,
        prompt_options=PROMPT_OPTIONS,
        prompt_groups=get_prompt_groups(),
        input_formats=INPUT_FORMATS,
        pair_sets=PAIR_SET_NAMES,
        run_id=run_id,
        status=status,
        error=error,
        random_seed=RANDOM_SEED,
        saved_sets=saved_sets,
        legacy_sets=legacy_sets,
    ), status_code


# tamamlanan pair sayilarini ve deney durumunu yerel json dosyasina yazar
def save_progress(run_folder, status):
    write_status(run_folder, status)


# Qwen deneyini ayri bir thread icinde calistirir
# tamamlandiginda model ve dataset kilitlerini serbest birakir
def experiment_worker(app, run_folder, pairs, pair_set, cancel_event):
    global active_job

    try:
        execute_web_run(
            PROJECT_FOLDER,
            run_folder,
            pairs,
            pair_set,
            cancel_event,
            lambda status: save_progress(run_folder, status),
            verifier_factory=verifier_factory,
            release_mlx=release_mlx_model,
        )

    except Exception:
        # hata mesajinin ayrintisi sadece Flask terminalinde gorunur
        app.logger.exception("Zero-shot web experiment failed")

    finally:
        # deney bittiginde yeni bir deney baslatilabilir
        with job_lock:
            if active_job is not None and active_job["run_id"] == run_folder.name:
                active_job = None

        model_lock.release()
        processing_lock.release()


# arastirmacinin deney ayarlarini sececegi sayfayi acar
@experiment_blueprint.get("/researcher/experiment")
def experiment_page():
    run_id = request.args.get("run_id", "")

    if not run_id:
        return render_experiment()

    if not valid_run_id(run_id):
        abort(404)

    try:
        status = read_run_status(PROJECT_FOLDER, run_id)

    except (FileNotFoundError, OSError, ValueError):
        abort(404)

    return render_experiment(
        run_id=run_id,
        status=status
    )


# web formundaki ayarlara gore yeni bir deney baslatir
@experiment_blueprint.post("/researcher/experiment/start")
def start_experiment():
    global active_job

    require_form_token()

    # henuz desteklenmeyen model veya prompt seceneklerini reddeder
    model_choice = request.form.get("model", "")
    prompt_choice = request.form.get("prompt", "")
    input_format = request.form.get("input_format", ORIGINAL_INPUT)
    pair_set = request.form.get("pair_set", "")
    analysis_mode = request.form.get("analysis_mode", "single")
    if analysis_mode not in ("single", "supplementary"):
        return render_experiment(error="Invalid analysis mode", status_code=400)

    if prompt_choice in LEGACY_IDS:
        prompt_choice = resolve_prompt_id(prompt_choice)

    if model_choice not in MODEL_OPTIONS or prompt_choice not in PROMPT_OPTIONS:
        return render_experiment(
            error="Selected model or prompt is not available",
            status_code=400
        )

    # mevcut qwen modeline iki ayri goruntu gonderiliyor
    if input_format not in INPUT_FORMATS:
        return render_experiment(
            error="Selected input format is not available",
            status_code=400
        )

    if input_format == CROPPED_INPUT and analysis_mode != "single":
        return render_experiment(
            error="Crop white margins requires Single pass",
            status_code=400
        )

    # Yeni seçimde formdaki sayılar kullanılır.
    # Tekrar kullanımda kayıtlı setin sayıları geçerlidir.
    selection_mode = request.form.get("selection_mode", "new")
    saved_id = request.form.get("saved_pair_set", "")

    if selection_mode not in ("new", "saved"):
        return render_experiment(
            error="Invalid pair selection mode",
            status_code=400
        )

    if selection_mode == "new":

        if pair_set not in PAIR_SET_NAMES:
            return render_experiment(
                error="Selected pair set is not available",
                status_code=400
            )

        try:
            genuine_count = parse_count("genuine_count")
            impostor_count = parse_count("impostor_count")

            if genuine_count + impostor_count == 0:
                raise ValueError(
                    "Select at least one genuine or impostor pair"
                )

        except ValueError as error:
            return render_experiment(
                error=str(error),
                status_code=400
            )

    elif not saved_id:
        return render_experiment(
            error="Select a saved pair set",
            status_code=400
        )

    # ayni anda iki deney veya dataset islemi baslamasini engeller
    if processing_lock is None or model_lock is None:
        return render_experiment(
            error="Experiment system is not configured",
            status_code=503
        )

    if not processing_lock.acquire(blocking=False):
        return render_experiment(
            error="Another dataset or experiment operation is running",
            status_code=409
        )

    if not model_lock.acquire(blocking=False):
        processing_lock.release()

        return render_experiment(
            error="Qwen is currently being used",
            status_code=409
        )

    # hata cikarsa kilitlerin acik kalmasini engeller
    started = False

    try:

        # Keep a log of input-quality exclusions for newly sampled cropped sets.
        exclusions = []
        # daha once hazirlanan csvlerden istenen sayida pair secer
        if selection_mode == "new":

            # Her yeni deney için yeni bir seed ile rastgele çift seçer.
            seed = new_seed()

            pairs = select_web_pairs(
                PROJECT_FOLDER,
                pair_set,
                genuine_count,
                impostor_count,
                seed=seed,
                input_format=input_format,
                exclusions=exclusions,
            )

            # Model çalışmadan önce tüm çiftleri kayıt altına alır.
            metadata, pairs = save_pair_set(
                PROJECT_FOLDER,
                pair_set,
                pairs,
                seed
            )

        else:

            # Önceki tamamlanmış deney veya daha önce
            # kaydedilen set tekrar kullanılır.
            if saved_id.startswith("legacy:"):

                metadata, pairs = import_legacy_set(
                    PROJECT_FOLDER,
                    saved_id[len("legacy:"):]
                )

            else:

                metadata, pairs = load_pair_set(
                    PROJECT_FOLDER,
                    saved_id
                )

        # Seed, çift sayıları ve kategori kayıtlı setten alınır.
        # Böylece deneyde kullanılan gerçek değerler saklanır.
        seed = metadata["random_seed"]
        pair_set = metadata["pair_set"]
        genuine_count = metadata["genuine_count"]
        impostor_count = metadata["impostor_count"]

        # Formdaki model ve prompt seçimi deneyin durum dosyasına aktarılır.
        run_folder, status = create_run(
            PROJECT_FOLDER,
            pair_set,
            genuine_count,
            impostor_count,
            model_choice=model_choice,
            prompt_choice=prompt_choice,
            pair_set_id=metadata["pair_set_id"],
            seed=seed,
            analysis_mode=analysis_mode,
            input_format=input_format,
        )

        if input_format == CROPPED_INPUT and selection_mode == "new":
            with (run_folder / "selection_quality_exclusions.csv").open(
                "w", encoding="utf-8-sig", newline=""
            ) as file:
                writer = csv.writer(file)
                writer.writerow(["pair_id", "reason"])
                writer.writerows(exclusions)

        cancel_event = Event()
        app = current_app._get_current_object()

        # deney ayri threadde calistigi icin web sayfasi hemen acilabilir
        worker = Thread(
            target=experiment_worker,
            args=(
                app,
                run_folder,
                pairs,
                pair_set,
                cancel_event
            ),
            daemon=True,
            name="lvlm-web-experiment",
        )

        with job_lock:
            active_job = {
                "run_id": run_folder.name,
                "cancel_event": cancel_event,
                "thread": worker
            }

            worker.start()

        started = True

    except (FileNotFoundError, ValueError, OSError) as error:

        # gizli yollar ve writer bilgilerini tarayicida aciklamiyoruz
        current_app.logger.warning(
            "Experiment setup failed: %s",
            error
        )

        return render_experiment(
            error="Experiment setup failed. Check the pair files and terminal output.",
            status_code=400
        )

    except Exception:

        current_app.logger.exception(
            "Unexpected experiment setup error"
        )

        return render_experiment(
            error="Experiment could not be started. Check the terminal output.",
            status_code=500
        )

    finally:

        if not started:
            model_lock.release()
            processing_lock.release()

    return redirect(
        url_for(
            "experiment.experiment_page",
            run_id=run_folder.name
        ),
        code=303
    )


# kullanici iptal tusuna basinca mevcut pair bittikten sonra deneyi durdurur
@experiment_blueprint.post("/researcher/experiment/cancel")
def cancel_experiment():
    require_form_token()

    run_id = request.form.get("run_id", "")

    if not valid_run_id(run_id):
        abort(400)

    with job_lock:

        if active_job is None or active_job["run_id"] != run_id:
            return redirect(
                url_for(
                    "experiment.experiment_page",
                    run_id=run_id
                ),
                code=303
            )

        active_job["cancel_event"].set()

    return redirect(
        url_for(
            "experiment.experiment_page",
            run_id=run_id
        ),
        code=303
    )


# sadece deneyin genel ilerleme bilgisini json olarak gosterir
@experiment_blueprint.get("/researcher/experiment/status/<run_id>")
def experiment_status(run_id):

    if not valid_run_id(run_id):
        abort(404)

    try:
        status = read_run_status(PROJECT_FOLDER, run_id)

    except (FileNotFoundError, OSError, ValueError):
        abort(404)

    # Flask yeniden baslatildiysa yarim kalan deneyi tamamlanmis gibi gostermeyiz
    if status["state"] in (
        "queued",
        "loading_model",
        "running",
        "cancel_requested"
    ):

        with job_lock:
            is_active = (
                active_job is not None
                and active_job["run_id"] == run_id
            )

        if not is_active:
            status["state"] = "interrupted"
            status["message"] = (
                "Experiment was interrupted. Check saved predictions."
            )

    response = jsonify(status)
    response.headers["Cache-Control"] = "no-store"

    return response