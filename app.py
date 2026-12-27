"""LVLM-Writer - Flask Web Application

Shows Home, User Portal, and Researcher Portal pages.
Compares two uploaded handwriting images with the local Qwen model.
Temporary images are deleted after each comparison.

Run: python app.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from datetime import timedelta
import secrets
import os
import warnings

from flask import Flask, jsonify, render_template, request, session
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from models.qwen import QwenWriterVerifier, check_model_files, find_local_model
from prompting.zero_shot import get_zero_shot_prompt
from models.qwen import ZERO_SHOT_PROMPT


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

# ayni anda birden fazla Qwen tahmini baslatilmasini engeller
model_lock = Lock()

# model dosyalarini sadece bilgisayardan kullaniriz
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Flask uygulamasini mevcut HTML ve CSS klasorlerine baglar
app = Flask(
    __name__,
    template_folder=str(PROJECT_FOLDER / "templates"),
    static_folder=str(PROJECT_FOLDER / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

# Kullanıcı hesabı olmadan CSRF koruması için rastgele oturum anahtarı oluşturur.
app.secret_key = secrets.token_urlsafe(48)

# tarayicidaki oturumu sadece HTTP ve ayni site uzerinden kullaniyoruz
app.config.update(
    # Şifresiz uygulama yalnızca yerel adresleri kabul eder.
    TRUSTED_HOSTS=["127.0.0.1", "localhost", "[::1]"],
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False,  # yerel HTTP adresi kullandigimiz icin False
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
)

# yuklenen dosyanin gercekten JPG veya PNG goruntusu olup olmadigini kontrol eder
def prepare_image(uploaded_file, destination, image_number):
    # dosya secilmediyse kullaniciya acik bir hata verir
    if uploaded_file is None or not uploaded_file.filename:
        raise ValueError(f"Please select Image {image_number}")

    # uzantiya degil dosyanin gercek goruntu formatina bakar
    try:
        with warnings.catch_warnings():
            # asiri buyuk goruntuler icin Pillow uyarisini hata olarak ele alir
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(uploaded_file.stream) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise ValueError(f"Image {image_number} must be a JPG or PNG file")

                # goruntunun boyutlarini yuklemeden once kontrol eder
                width, height = image.size
                if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                    raise ValueError(f"Image {image_number} has unsupported dimensions")

                # bozuk dosyalarin daha sonra modelde hata vermesini engeller
                image.load()
                image = ImageOps.exif_transpose(image)

                # seffaf PNG goruntulerini beyaz arka planla duzenler
                if image.mode == "RGBA" or "transparency" in image.info:
                    transparent = image.convert("RGBA")
                    clean_image = Image.new("RGB", transparent.size, "white")
                    clean_image.paste(transparent, mask=transparent.getchannel("A"))
                else:
                    clean_image = image.convert("RGB")

                # yuklenen adi kullanmadan gecici JPG dosyasi olusturur
                clean_image.save(destination, format="JPEG", quality=95)

    except ValueError:
        raise
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError(f"Image {image_number} is not a readable JPG or PNG image") from error


# Qwen modelini ilk ihtiyacta yukler daha sonraki karsilastirmalarda ayni modeli kullanir
def get_verifier():
    global verifier

    # onceki karsilastirmada olusturulan modeli yeniden kullanir
    if verifier is not None:
        return verifier

    # modelin sadece yerel onbellekteki dosyalarini kontrol eder
    model_folder = find_local_model()
    if not check_model_files(model_folder):
        raise RuntimeError("Local Qwen model files were not found")

    # model yuklemesi verify_pair icindeki load_model fonksiyonunda yapilir
    verifier = QwenWriterVerifier(model_folder)
    return verifier


# iki gecici goruntuyu zero-shot prompt ile Qwen modeline gonderir
def compare_uploaded_images(first_upload, second_upload):
    # iki ayri web isteginin ayni anda bellekteki modeli kullanmasini engeller
    if not model_lock.acquire(blocking=False):
        raise RuntimeError("Another comparison is running")

    try:
        # modelin kullandigi prompt ile prompting modulundeki prompt ayni olmalidir
        if ZERO_SHOT_PROMPT != get_zero_shot_prompt():
            raise RuntimeError("The Qwen and Zero-shot prompts do not match")

        # dosyalar sadece bu karsilastirma boyunca gecici klasorde tutulur
        with TemporaryDirectory(prefix="lvlm_user_") as folder:
            first_path = Path(folder) / "image_1.jpg"
            second_path = Path(folder) / "image_2.jpg"

            # iki yuklemeyi kontrol eder ve modele uygun JPG haline getirir
            prepare_image(first_upload, first_path, 1)
            prepare_image(second_upload, second_path, 2)

            # onceki terminal testinde kullandigimiz Qwen sinifini kullanir
            qwen = get_verifier()
            result = qwen.verify_pair(first_path, second_path)

        # TemporaryDirectory blogu bittiginde gecici goruntuler silinmis olur
        return result
    finally:
        # hata olsa bile modeli diger karsilastirmalar icin serbest birakir
        model_lock.release()


# uygulamanin ana sayfasini acar
@app.get("/")
def home():
    return render_template("index.html", page_title="Home")


# normal kullanicinin iki goruntu yukleyip tahmin alabilecegi sayfayi acar
@app.route("/user", methods=["GET", "POST"])
def user_portal():
    # sayfa ilk acildiginda henuz sonuc bulunmaz
    if request.method == "GET":
        return render_template("user.html", page_title="User Portal")

    # yuklenen iki goruntuyu Flask isteginden alir
    first_upload = request.files.get("image_1")
    second_upload = request.files.get("image_2")

    try:
        # gercek Qwen tahminini calistirir
        result = compare_uploaded_images(first_upload, second_upload)

        # sadece 1 veya 0 olan tahminleri sonuc olarak gosterir
        prediction = result.get("prediction")
        if prediction == 1:
            decision = "Same Writer"
        elif prediction == 0:
            decision = "Different Writer"
        else:
            decision = "No Decision"

        # gorselleri veya modelin ham cevabini sayfaya eklemez
        return render_template(
            "user.html", page_title="User Portal", decision=decision,
            prediction=prediction,
        )

    except ValueError as error:
        # dosya secimi veya goruntu formati hatalarini kullaniciya gosterir
        return render_template("user.html", page_title="User Portal", error=str(error)), 400
    except RuntimeError as error:
        # model mesgul veya yerel dosyalari eksikse genel bir mesaj verir
        if str(error) == "Another comparison is running":
            message = "Another comparison is running. Please try again after it finishes."
            status_code = 409
        else:
            app.logger.exception("User comparison failed")
            message = "Verification could not be completed. Please check the terminal output."
            status_code = 503
        return render_template("user.html", page_title="User Portal", error=message), status_code
    except Exception:
        # beklenmeyen modellerin hata ayrintilarini tarayiciya gondermez
        app.logger.exception("Unexpected Qwen comparison error")
        return render_template(
            "user.html", page_title="User Portal",
            error="Verification could not be completed. Please check the terminal output.",
        ), 500


# formlari baska sitelerden gelen sahte isteklere karsi koruyan anahtari uretir
def get_csrf_token():
    # her tarayici oturumu icin rastgele bir token olusturur
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)
    return session["csrf_token"]


# HTML formlarına CSRF tokenini verir; giriş durumu artık kullanılmaz.
@app.context_processor
def researcher_template_values():
    return {"csrf_token": get_csrf_token}


# arastirmaci sayfalarinin tarayici onbelleginde saklanmasini engeller
@app.after_request
def prevent_researcher_cache(response):
    if request.path.startswith("/researcher"):
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


# Researcher Portal sayfasını hesap veya şifre istemeden açar.
@app.get("/researcher")
def researcher_portal():
    return render_template("researcher.html", page_title="Researcher Portal")


# researcher dataset ve pair ekraninin adreslerini Flask uygulamasina baglar
from routes.dataset_pairs import dataset_pairs_blueprint
app.register_blueprint(dataset_pairs_blueprint)

# UI-2 experiment ekranini mevcut model ve dataset kilitleriyle birlikte baglar
from routes.dataset_pairs import processing_lock
from routes.experiment_controls import experiment_blueprint, configure_experiment
configure_experiment(model_lock, processing_lock, get_verifier)
app.register_blueprint(experiment_blueprint)


# UI-3 sonuc karsilastirma ve rapor indirme ekranlarini uygulamaya baglar
from routes.results_reports import results_blueprint
app.register_blueprint(results_blueprint)


# yalnizca Flask uygulamasinin calistigini kontrol eder
@app.get("/health")
def health():
    return jsonify({"application": "LVLM-Writer", "status": "ok", "stage": "researcher_portal"})


# yukleme sinirini asan dosyalari acik bir hata mesaji ile reddeder
@app.errorhandler(RequestEntityTooLarge)
def upload_too_large(error):
    return render_template(
        "user.html", page_title="User Portal",
        error="The total upload size must be 16 MB or less.",
    ), 413


# bulunmayan sayfalarda 404 hata ekrani gosterir
@app.errorhandler(404)
def page_not_found(error):
    return render_template("404.html", page_title="Page Not Found"), 404


# dosya dogrudan calistirildiginda yerel Flask sunucusunu baslatir
if __name__ == "__main__":
    print(f"Starting LVLM-Writer at http://{HOST}:{PORT}")
    app.run(host=HOST, port=PORT, debug=False)