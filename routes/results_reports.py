"""LVLM-Writer - Researcher Results and Reports

Shows saved experiment results and compares completed Zero-shot runs.
Creates Excel and HTML reports using the existing report modules.
Pages and reports are available in the local Researcher Portal.
"""

from pathlib import Path
import csv
import hmac
import json
import re

from io import BytesIO
from PIL import Image, ImageOps

from flask import Blueprint, abort, current_app, redirect, render_template, request, send_file, session, url_for

# Mevcut raporlara yeni analizleri ekleyen modülü kullanır.
from excel_reports.report_extras import generate_extended_reports

# Görüntü yollarının Database klasörü içerisinde olduğunu kontrol eder.
from models.qwen import get_image_path


# deney sonuclarinin bulundugu ana klasoru belirliyoruz
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
RUNS_FOLDER = PROJECT_FOLDER / "outputs" / "experiments"

# sadece yazilimimizin olusturdugu deney kimliklerini kabul ediyoruz
RUN_ID_PATTERN = re.compile(
    r"^zero_shot(?:_web)?_[0-9]{8}_[0-9]{6}_[0-9]{6}$"
)

# indirilebilecek raporlarin dosya adlarini sabit tutuyoruz
REPORT_FILES = {
    "excel": "LVLM_Writer_Zero_Shot_Report.xlsx",
    "html": "LVLM_Writer_Experiment_Report.html",
}

# devam eden deneyleri tamamlanmis bir deney gibi gostermiyoruz
FINISHED_STATES = {
    "completed",
    "cancelled"
}

# sadece researcher sayfalarinda kullanilacak blueprint
results_blueprint = Blueprint(
    "results",
    __name__
)


# Hesap veya şifre gerekmez; form işlemlerinde CSRF kontrolü devam eder.
# rapor olusturma formunun gercek oturumdan geldigini kontrol ediyoruz
def require_form_token():

    expected = session.get("csrf_token", "")
    received = request.form.get("csrf_token", "")

    if not expected or not hmac.compare_digest(expected, received):

        abort(
            400,
            description="Invalid form token"
        )


# deney klasorunu sadece outputs/experiments altinda ariyoruz
def get_run_folder(run_id):

    # farkli dosyalara erisim saglayabilecek kimlikleri reddediyoruz
    if not RUN_ID_PATTERN.fullmatch(run_id or ""):
        abort(404)

    parent = RUNS_FOLDER.resolve()

    run_folder = (
        parent / run_id
    ).resolve()

    # sembolik baglanti ile proje disindaki klasorlere gecilmesini engelliyoruz
    if run_folder.parent != parent or not run_folder.is_dir():
        abort(404)

    return run_folder


# CSV dosyalarinda metric ve value sutunlarinin bulunmasini kontrol ediyoruz
def read_metric_file(path):

    if not path.is_file():
        return None

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not {"metric", "value"}.issubset(
            reader.fieldnames or []
        ):

            raise ValueError(
                f"Invalid CSV columns: {path.name}"
            )

        return {
            row["metric"]: row["value"]
            for row in reader
        }


# sayisal olmayan metrikleri yanlislikla sifir olarak gostermiyoruz
def format_rate(value):

    if value is None or value == "":
        return "N/A"

    try:

        return f"{float(value) * 100:.2f}%"

    except (TypeError, ValueError):

        return "N/A"


# deneyin tamamlanip tamamlanmadigini kaydedilen durumdan okuyoruz
def read_state(run_folder, summary):

    status_file = run_folder / "web_status.json"

    if status_file.is_file():

        try:

            with status_file.open(
                "r",
                encoding="utf-8"
            ) as file:

                state = json.load(file).get(
                    "state",
                    "unknown"
                )

            # yarim kalmis kayitlarda rapor butonunu aktif etmiyoruz
            return (
                state
                if state in FINISHED_STATES | {
                    "failed",
                    "interrupted"
                }
                else "in_progress"
            )

        except (OSError, ValueError, TypeError):

            return "unknown"

    # terminal uzerinden olusturulan deneylerde web_status dosyasi bulunmaz
    if summary and summary.get("run_status") in FINISHED_STATES:

        return summary["run_status"]

    if (
        (run_folder / "metrics.csv").is_file()
        and (run_folder / "predictions.csv").is_file()
    ):

        return "completed"

    return "unknown"


# tek bir deneyin raporda gosterecegimiz temel bilgilerini hazirliyoruz
def get_run_info(run_folder):

    summary = read_metric_file(
        run_folder / "summary.csv"
    )

    metrics = read_metric_file(
        run_folder / "metrics.csv"
    )

    state = read_state(
        run_folder,
        summary
    )

    # metrics dosyasi olmadan accuracy gibi degerler olusturmuyoruz
    metrics = metrics or {}
    summary = summary or {}

    usable = (
        state in FINISHED_STATES
        and bool(metrics)
        and (run_folder / "predictions.csv").is_file()
    )

    # Yeni deneylerde set kimliği özetten veya henüz
    # bitmediyse durum dosyasından okunur.
    status = {}

    try:

        status = json.loads(
            (run_folder / "web_status.json").read_text(
                encoding="utf-8"
            )
        )

    except (OSError, ValueError):

        pass

    return {

        "run_id": run_folder.name,

        "pair_set_id": (
            summary.get("pair_set_id")
            or status.get("pair_set_id")
            or "Not recorded"
        ),

        "random_seed": (
            summary.get("random_seed")
            or status.get("random_seed", "Not recorded")
        ),

        "state": state,

        "ready": usable,

        "model": (
            summary.get("model_id")
            or status.get("model_id")
            or "Not recorded"
        ),

        "prompt": (
            (summary.get("prompt_id") or status.get("prompt_id") or "")
            + (" - " if (summary.get("prompt_id") or status.get("prompt_id")) else "")
            + (summary.get("prompt_name") or status.get("prompt_name") or "Not recorded")
        ),

        "pair_set": {
            "fixed": "Fixed Task 1",
            "cross": "Cross-Condition",
            "all": "All Available Pair Sets"
        }.get(
            summary.get("pair_set"),
            summary.get("pair_set") or "Not recorded"
        ),

        "total": metrics.get(
            "total_pairs",
            "N/A"
        ),

        "evaluated": metrics.get(
            "evaluated_pairs",
            "N/A"
        ),

        "accuracy": format_rate(
            metrics.get("accuracy")
        ),

        "far": format_rate(
            metrics.get("far")
        ),

        "frr": format_rate(
            metrics.get("frr")
        ),

        "coverage": format_rate(
            metrics.get("coverage")
        ),

        "eer": "Not calculated",

        "has_excel": (
            run_folder / REPORT_FILES["excel"]
        ).is_file(),

        "has_html": (
            run_folder / REPORT_FILES["html"]
        ).is_file(),
    }


# kaydedilen deneyleri yenilerden eskilere dogru listeliyoruz
def list_saved_runs():

    if not RUNS_FOLDER.is_dir():
        return []

    # deney dosyalarini tek tek kontrol ediyoruz ve hatali kaydi atliyoruz
    found = []

    for folder in sorted(
        RUNS_FOLDER.iterdir(),
        key=lambda p: p.name,
        reverse=True
    ):

        if not folder.is_dir() or not RUN_ID_PATTERN.fullmatch(folder.name):
            continue

        try:

            # baska yerlere yonlendiren klasorleri okumuyoruz
            if folder.resolve().parent != RUNS_FOLDER.resolve():
                continue

            found.append(
                get_run_info(folder)
            )

        except (OSError, ValueError, KeyError) as error:

            current_app.logger.warning(
                "Could not read experiment %s: %s",
                folder.name,
                error
            )

    return found


# secilen iki deneyin metriklerini karsilastirmak icin hazirliyoruz
def select_comparison(
    runs,
    first_id,
    second_id
):

    available = {
        run["run_id"]: run
        for run in runs
        if run["ready"]
    }

    ids = list(available)

    # secim yapilmadiysa son iki tamamlanmis deneyi gosteriyoruz
    if first_id is None:

        first_id = ids[0] if ids else ""

    if second_id is None:

        second_id = next(
            (
                name
                for name in ids
                if name != first_id
            ),
            ""
        )

    # kullanicinin secmedigi veya tamamlanmamis bir deneyi karsilastirmiyoruz
    first = available.get(first_id)
    second = available.get(second_id)

    if second and first_id == second_id:

        second = None

    return first, second


# kaydedilen deneyleri ve secilen deneylerin sonuclarini gosteriyoruz
@results_blueprint.get("/researcher/results")
def results_page():

    runs = list_saved_runs()

    first, second = select_comparison(
        runs,
        request.args.get("first"),
        request.args.get("second"),
    )

    message = {
        "reports_ready": (
            "Excel and HTML reports were created "
            "for the selected experiment"
        )
    }.get(
        request.args.get("message", "")
    )

    return render_template(
        "researcher_results.html",
        page_title="Results Comparison and Reports",
        runs=runs,
        completed_runs=[
            run
            for run in runs
            if run["ready"]
        ],
        first=first,
        second=second,
        message=message,
    )


# raporlarin yalnizca bitmis ve metrikleri kaydedilmis deneylerden olusmasini sagliyoruz
def ready_run(run_id):

    run_folder = get_run_folder(run_id)

    try:

        info = get_run_info(run_folder)

    except (OSError, ValueError, KeyError):

        abort(404)

    if not info["ready"]:

        abort(
            409,
            description="Experiment results are not ready"
        )

    return run_folder


# daha once hazirladigimiz excel ve html kodlarini yeniden kullaniyoruz
@results_blueprint.post("/researcher/results/<run_id>/generate")
def create_reports(run_id):

    require_form_token()

    run_folder = ready_run(run_id)

    try:

        # iki raporu da sadece secilen deneyin kendi klasorune kaydediyoruz
        # Mevcut raporları üretir ve yeni analizleri dosyalara ekler.
        generate_extended_reports(
            run_folder
        )

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        TypeError,
        OSError,
        ImportError
    ):

        current_app.logger.exception(
            "Report generation failed for %s",
            run_id
        )

        abort(
            500,
            description="Report generation failed. Check the Flask terminal"
        )

    return redirect(
        url_for(
            "results.results_page",
            first=run_id,
            message="reports_ready"
        ),
        code=303
    )


# belirli ve izin verilen rapor dosyasini arastirmaciya indiriyoruz
@results_blueprint.get("/researcher/results/<run_id>/download/<report_type>")
def download_report(run_id, report_type):

    if report_type not in REPORT_FILES:

        abort(404)

    run_folder = ready_run(run_id)

    report_path = (
        run_folder / REPORT_FILES[report_type]
    )

    if not report_path.is_file():

        abort(
            404,
            description="Generate the report before downloading"
        )

    # dosya adi kullanicidan alinmadigi icin rastgele dosya okunamaz
    return send_file(
        report_path,
        as_attachment=True,
        download_name=REPORT_FILES[report_type]
    )


# Kaydedilmiş deneyin çiftlerini CSV dosyasından okur.
# Tarayıcıya gerçek görüntü dosya yollarını göndermez.
def read_preview_pairs(run_id):

    run_folder = ready_run(run_id)

    with (run_folder / "predictions.csv").open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(
            csv.DictReader(file)
        )


# Yalnızca seçilen deneyde bulunan ve tekil olan
# pair ID değerini kabul eder.
def find_preview_pair(rows, pair_id):

    matches = [
        row
        for row in rows
        if row.get("pair_id") == pair_id
    ]

    if len(matches) != 1:

        abort(404)

    return matches[0]


# Kullanıcı önizlemeyi açana ve pair seçene kadar
# hiçbir görüntü tarayıcıya yüklenmez.
@results_blueprint.get("/researcher/results/<run_id>/preview")
def pair_preview(run_id):

    rows = read_preview_pairs(run_id)

    pair_id = request.args.get(
        "pair_id",
        ""
    )

    selected = (
        find_preview_pair(rows, pair_id)
        if pair_id
        else None
    )

    return render_template(
        "researcher_pair_preview.html",
        page_title="Pair Preview",
        run_id=run_id,
        pairs=[
            row["pair_id"]
            for row in rows
        ],
        selected=(
            selected["pair_id"]
            if selected
            else ""
        ),
    )


# Görüntüyü kayıtlı pair üzerinden bulur.
# Kullanıcıdan doğrudan dosya yolu kabul etmez.
@results_blueprint.get("/researcher/results/<run_id>/preview/image/<int:side>")
def preview_image(run_id, side):

    # Bir pair içerisinde yalnızca iki görüntü bulunabilir.
    if side not in (1, 2):

        abort(404)

    row = find_preview_pair(
        read_preview_pairs(run_id),
        request.args.get("pair_id", "")
    )

    try:

        # Mevcut Database yol kontrolü kullanılır.
        path = get_image_path(
            PROJECT_FOLDER,
            row[f"image_{side}_path"]
        )

        # Orijinal dosyayı değiştirmeden,
        # metadata içermeyen bir önizleme oluşturur.
        with Image.open(path) as image:

            if (
                image.format not in {"JPEG", "PNG"}
                or image.width * image.height > 16_000_000
            ):

                abort(404)

            image = ImageOps.exif_transpose(
                image
            ).convert("RGB")

            # Görüntünün en-boy oranını koruyarak
            # önizleme boyutunu sınırlar.
            image.thumbnail(
                (1400, 1400)
            )

            buffer = BytesIO()

            image.save(
                buffer,
                format="JPEG",
                quality=90
            )

            buffer.seek(0)

    except (
        OSError,
        ValueError,
        KeyError,
        Image.DecompressionBombError
    ):

        abort(404)

    # Önizleme bellekte oluşturulur ve kalıcı dosya olarak kaydedilmez.
    response = send_file(
        buffer,
        mimetype="image/jpeg",
        max_age=0
    )

    # Araştırma görüntülerinin tarayıcı önbelleğine yazılmasını engeller.
    response.headers["Cache-Control"] = "no-store"

    return response