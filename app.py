"""LVLM-Writer - Flask Web Application

Shows Home, User Portal, and Researcher Portal pages.
Compares handwriting images using the selected local LVLM.
Temporary images are deleted after each comparison.

Run: python app.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from datetime import timedelta

import secrets
import os
import sys
import hmac
import warnings

from flask import Flask, jsonify, render_template, request, session

from PIL import Image, ImageOps, UnidentifiedImageError

from werkzeug.exceptions import RequestEntityTooLarge

from models.qwen import (
    QwenWriterVerifier,
    check_model_files,
    check_python_packages,
    find_local_model,
    ZERO_SHOT_PROMPT
)

from prompting.zero_shot import get_zero_shot_prompt

# Researcher Portal ile aynı model seçeneklerini kullanır.
from models.lmstudio import (
    MODEL_OPTIONS,
    model_metadata,
    LMStudioWriterVerifier, MLXPromptVerifier
)
from prompting.cot.fast_evidence import FAST_PROMPT_ID


# ana proje klasorunu otomatik bulur
PROJECT_FOLDER = Path(__file__).resolve().parent

# uygulamayi sadece kendi bilgisayarimizda calistiriyoruz
HOST = "127.0.0.1"
PORT = 5050

# iki goruntu icin toplam yukleme siniri 16 MB
MAX_UPLOAD_BYTES = 16 * 1024 * 1024

# cok buyuk goruntulerin bellek tuketmesini engeller
MAX_IMAGE_PIXELS = 16_000_000

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# modeli her istekte yeniden yuklemek yerine bellekte tutuyoruz
verifier = None

# User ve Researcher Portal aynı anda model çalıştıramaz.
model_lock = Lock()

# model dosyalarini sadece bilgisayardan kullaniriz
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# User Portal uses the compact evidence comparison in one request.
USER_PROMPT = FAST_PROMPT_ID

# İşletim sistemine göre başlangıçta uygun model seçilir.
DEFAULT_USER_MODEL = (
    "qwen35" if sys.platform == "win32" else "qwen"
)


# Flask uygulamasini mevcut HTML ve CSS klasorlerine baglar
app = Flask(
    __name__,
    template_folder=str(PROJECT_FOLDER / "templates"),
    static_folder=str(PROJECT_FOLDER / "static"),
)

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

# CSRF tokenlari icin rastgele oturum anahtari; kullanici hesabi gerekmez
app.secret_key = secrets.token_urlsafe(48)

# tarayicidaki oturumu sadece HTTP ve ayni site uzerinden kullaniyoruz
app.config.update(
    TRUSTED_HOSTS=["127.0.0.1", "localhost", "[::1]"],
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False,
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
)


# yuklenen dosyanin gercekten JPG veya PNG goruntusu olup olmadigini kontrol eder
def prepare_image(uploaded_file, destination, image_number):

    # dosya secilmediyse kullaniciya acik bir hata verir
    if uploaded_file is None or not uploaded_file.filename:

        raise ValueError(
            f"Please select Image {image_number}"
        )

    # uzantiya degil dosyanin gercek goruntu formatina bakar
    try:

        with warnings.catch_warnings():

            # asiri buyuk goruntuler icin Pillow uyarisini hata olarak ele alir
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(uploaded_file.stream) as image:

                if image.format not in {"JPEG", "PNG"}:

                    raise ValueError(
                        f"Image {image_number} must be a JPG or PNG file"
                    )

                # goruntunun boyutlarini yuklemeden once kontrol eder
                width, height = image.size

                if (
                    width <= 0
                    or height <= 0
                    or width * height > MAX_IMAGE_PIXELS
                ):

                    raise ValueError(
                        f"Image {image_number} has unsupported dimensions"
                    )

                # bozuk dosyalarin daha sonra modelde hata vermesini engeller
                image.load()

                image = ImageOps.exif_transpose(image)

                # seffaf PNG goruntulerini beyaz arka planla duzenler
                if (
                    image.mode == "RGBA"
                    or "transparency" in image.info
                ):

                    transparent = image.convert("RGBA")

                    clean_image = Image.new(
                        "RGB",
                        transparent.size,
                        "white"
                    )

                    clean_image.paste(
                        transparent,
                        mask=transparent.getchannel("A")
                    )

                else:

                    clean_image = image.convert("RGB")

                # yuklenen adi kullanmadan gecici JPG dosyasi olusturur
                clean_image.save(
                    destination,
                    format="JPEG",
                    quality=95
                )

    except ValueError:

        raise

    except (
        OSError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning
    ) as error:

        raise ValueError(
            f"Image {image_number} is not a readable JPG or PNG image"
        ) from error


# Qwen modelini ilk ihtiyacta yukler daha sonraki karsilastirmalarda ayni modeli kullanir
def get_verifier():

    global verifier

    # onceki karsilastirmada olusturulan modeli yeniden kullanir
    if verifier is not None:

        return verifier

    # modelin sadece yerel onbellekteki dosyalarini kontrol eder
    model_folder = find_local_model()

    if not check_model_files(model_folder):

        raise RuntimeError(
            "Local Qwen model files were not found"
        )

    # model yuklemesi verify_pair icindeki load_model fonksiyonunda yapilir
    verifier = QwenWriterVerifier(model_folder)

    return verifier


# Free the cached MLX model when switching to LM Studio.
# Call only while holding model_lock.
def release_verifier():
    global verifier
    if verifier is None:
        return
    verifier = None
    import gc
    gc.collect()
    try:
        import mlx.core as mx
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception as error:
        print("MLX cache cleanup warning:", error, flush=True)


# Kullanıcının seçtiği modele uygun doğrulama bileşenini oluşturur.
# Researcher Portal'daki mevcut model bağlantılarını tekrar kullanır.
def get_user_verifier(model_choice):

    # Yalnızca sistemde tanımlanmış modeller kabul edilir.
    if model_choice not in MODEL_OPTIONS:

        raise ValueError(
            "Please select a valid model."
        )

    # MLX modeli seçildiğinde mevcut yerel model kullanılır.
    if model_choice == "qwen":

        if sys.platform != "darwin":

            raise RuntimeError(
                "The MLX model requires a compatible Mac."
            )

        missing = check_python_packages()

        if missing:

            raise RuntimeError(
                "Missing MLX packages: " + ", ".join(missing)
            )

        # Standart zero-shot promptlarının eşleştiğini kontrol eder.
        if ZERO_SHOT_PROMPT != get_zero_shot_prompt():

            raise RuntimeError(
                "The Qwen and Zero-shot prompts do not match"
            )

        return MLXPromptVerifier(get_verifier(), USER_PROMPT)

    release_verifier()

    # LM Studio modellerinin gerçek model kimliğini ortak modülden alır.
    metadata = model_metadata(
        model_choice,
        USER_PROMPT
    )

    # Qwen2.5 veya Qwen3.5 modeline yerel API üzerinden bağlanır.
    return LMStudioWriterVerifier(
        metadata["model_id"],
        USER_PROMPT
    )


# İki geçici görüntüyü seçilen modele gönderir.
def compare_uploaded_images(
    first_upload,
    second_upload,
    model_choice
):

    # iki ayri web isteginin ayni anda bellekteki modeli kullanmasini engeller
    if not model_lock.acquire(blocking=False):

        raise RuntimeError(
            "Another comparison is running"
        )

    try:

        # dosyalar sadece bu karsilastirma boyunca gecici klasorde tutulur
        with TemporaryDirectory(prefix="lvlm_user_") as folder:

            first_path = Path(folder) / "image_1.jpg"

            second_path = Path(folder) / "image_2.jpg"

            # iki yuklemeyi kontrol eder ve modele uygun JPG haline getirir
            prepare_image(
                first_upload,
                first_path,
                1
            )

            prepare_image(
                second_upload,
                second_path,
                2
            )

            # Formda seçilen modeli hazırlar.
            selected_verifier = get_user_verifier(
                model_choice
            )

            # Modelin çalışmaya hazır olduğunu kontrol eder.
            selected_verifier.load_model()

            # İki görüntü için tek bir doğrulama işlemi gerçekleştirir.
            result = selected_verifier.verify_pair(
                first_path,
                second_path
            )

        # TemporaryDirectory blogu bittiginde gecici goruntuler silinmis olur
        return result

    finally:

        # hata olsa bile modeli diger karsilastirmalar icin serbest birakir
        model_lock.release()


# User Portal'ın ortak şablon bilgilerini hazırlar.
# Hata oluştuğunda kullanıcının model seçimi korunur.
def render_user(
    model_choice=DEFAULT_USER_MODEL,
    **kwargs
):

    return render_template(
        "user.html",
        page_title="User Portal",
        model_options=MODEL_OPTIONS,
        selected_model=model_choice,
        **kwargs
    )


# uygulamanin ana sayfasini acar
@app.get("/")
def home():

    return render_template(
        "index.html",
        page_title="Home"
    )


# normal kullanicinin iki goruntu yukleyip tahmin alabilecegi sayfayi acar
@app.route("/user", methods=["GET", "POST"])
def user_portal():

    # sayfa ilk acildiginda henuz sonuc bulunmaz
    if request.method == "GET":

        return render_user()

    # Kullanıcının form üzerinden seçtiği modeli alır.
    model_choice = request.form.get(
        "model",
        ""
    )

    # Formun mevcut tarayıcı oturumundan gönderildiğini kontrol eder.
    expected = session.get("csrf_token", "")

    received = request.form.get("csrf_token", "")

    if not expected or not hmac.compare_digest(
        expected,
        received
    ):

        return render_user(
            error="Please refresh the page and try again."
        ), 400

    # Tanımlanmamış bir model kimliğinin kullanılmasını engeller.
    if model_choice not in MODEL_OPTIONS:

        return render_user(
            error="Please select a valid model."
        ), 400

    # yuklenen iki goruntuyu Flask isteginden alir
    first_upload = request.files.get("image_1")

    second_upload = request.files.get("image_2")

    try:

        # Kullanıcının seçtiği model ile gerçek tahmini çalıştırır.
        result = compare_uploaded_images(
            first_upload,
            second_upload,
            model_choice
        )

        # sadece 1 veya 0 olan tahminleri sonuc olarak gosterir
        prediction = result.get("prediction")

        if prediction == 1:

            decision = "Same Writer"

        elif prediction == 0:

            decision = "Different Writer"

        else:

            decision = "No Decision"

        # gorselleri veya modelin ham cevabini sayfaya eklemez
        # Kullanılan modelin adı sonuçla birlikte gösterilir.
        return render_user(
            model_choice=model_choice,
            decision=decision,
            prediction=prediction,
            result_model=MODEL_OPTIONS[model_choice]
        )

    except ValueError as error:

        # dosya secimi veya goruntu formati hatalarini kullaniciya gosterir
        return render_user(
            model_choice=model_choice,
            error=str(error)
        ), 400

    except RuntimeError as error:

        # model mesgul veya yerel dosyalari eksikse genel bir mesaj verir
        if str(error) == "Another comparison is running":

            message = (
                "Another verification is running. "
                "Please try again when it finishes."
            )

            status_code = 409

        elif (
            model_choice == "qwen"
            and sys.platform != "darwin"
        ):

            message = (
                "This model requires a compatible Mac. "
                "Please select an LM Studio model."
            )

            status_code = 503

        else:

            app.logger.exception(
                "User comparison failed"
            )

            if model_choice != "qwen":

                message = (
                    "The selected model is unavailable. "
                    "Check that LM Studio is running "
                    "and the selected model is available."
                )

            else:

                message = (
                    "The selected model is unavailable. "
                    "Please check its installation."
                )

            status_code = 503

        return render_user(
            model_choice=model_choice,
            error=message
        ), status_code

    except OSError:

        # Yerel model sunucusuyla bağlantı kurulamadığında
        # kullanıcıya teknik hata ayrıntıları gösterilmez.
        app.logger.exception(
            "Local model connection failed"
        )

        return render_user(
            model_choice=model_choice,
            error=(
                "Could not connect to the selected model. "
                "Check the local model server."
            )
        ), 503

    except Exception:

        # beklenmeyen modellerin hata ayrintilarini tarayiciya gondermez
        app.logger.exception(
            "Unexpected comparison error"
        )

        return render_user(
            model_choice=model_choice,
            error=(
                "Verification could not be completed. "
                "Please try again."
            )
        ), 500


# formlari baska sitelerden gelen sahte isteklere karsi koruyan anahtari uretir
def get_csrf_token():

    # her tarayici oturumu icin rastgele bir token olusturur
    if "csrf_token" not in session:

        session["csrf_token"] = secrets.token_urlsafe(32)

    return session["csrf_token"]


# HTML formlarinda CSRF tokeni kullanmaya devam ediyoruz
@app.context_processor
def researcher_template_values():

    return {
        "csrf_token": get_csrf_token
    }


# Araştırmacı ve kullanıcı sonuçlarının tarayıcı önbelleğinde saklanmasını engeller.
@app.after_request
def prevent_researcher_cache(response):

    if (
        request.path.startswith("/researcher")
        or request.path.startswith("/user")
    ):

        response.headers["Cache-Control"] = "no-store"

    response.headers["X-Content-Type-Options"] = "nosniff"

    return response


# arastirmaci portali hesap veya sifre istemeden acilir
@app.get("/researcher")
def researcher_portal():

    return render_template(
        "researcher.html",
        page_title="Researcher Portal"
    )


# researcher dataset ve pair ekraninin adreslerini Flask uygulamasina baglar
from routes.dataset_pairs import dataset_pairs_blueprint

app.register_blueprint(dataset_pairs_blueprint)


# Deney ekranını mevcut model ve dataset kilitleriyle birlikte bağlar.
from routes.dataset_pairs import processing_lock

from routes.experiment_controls import (
    experiment_blueprint,
    configure_experiment
)

configure_experiment(
    model_lock,
    processing_lock,
    get_verifier,
    release_verifier
)

app.register_blueprint(experiment_blueprint)


# Sonuç karşılaştırma ve rapor indirme ekranlarını uygulamaya bağlar.
from routes.results_reports import results_blueprint

app.register_blueprint(results_blueprint)


# yalnizca Flask uygulamasinin calistigini kontrol eder
@app.get("/health")
def health():

    return jsonify({
        "application": "LVLM-Writer",
        "status": "ok",
        "stage": "researcher_portal"
    })


# yukleme sinirini asan dosyalari acik bir hata mesaji ile reddeder
@app.errorhandler(RequestEntityTooLarge)
def upload_too_large(error):

    return render_user(
        error="The total upload size must be 16 MB or less."
    ), 413


# bulunmayan sayfalarda 404 hata ekrani gosterir
@app.errorhandler(404)
def page_not_found(error):

    return render_template(
        "404.html",
        page_title="Page Not Found"
    ), 404


# dosya dogrudan calistirildiginda yerel Flask sunucusunu baslatir
if __name__ == "__main__":

    print(
        f"Starting LVLM-Writer at http://{HOST}:{PORT}"
    )

    app.run(
        host=HOST,
        port=PORT,
        debug=False
    )