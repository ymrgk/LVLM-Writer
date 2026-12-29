"""LVLM-Writer - Qwen Model

Checks the local Qwen3-VL environment and compares two handwriting images.
Uses the original Database image paths without changing the files.

Run environment check: python models/qwen.py --check
Run one genuine pair: python models/qwen.py --test
"""

# Mac bilgisayardaki model dosyalarını ve CSV yollarını kontrol edeceğimiz kütüphaneler
from pathlib import Path  # dosya ve klasor yollarini bulmak icin
import argparse  # terminalden verilen komutlari okumak icin
import csv  # genuine pair bilgilerini csv dosyasindan okumak icin
import importlib.util  # gerekli kutuphaneler yuklu mu diye kontrol etmek icin
import platform  # bilgisayarin islemci turunu ogrenmek icin
import sys  # kullanilan python surumunu gostermek icin


# kullanacagimiz qwen modelinin hugging face kimligi
# 4-bit sürümü Mac üzerinde MLX ile çalıştıracağız
MODEL_ID = "mlx-community/Qwen3-VL-8B-Instruct-4bit"

# modelin iki el yazisini karsilastirirken kullanacagi soru
# ground truth bilgisini modele vermiyoruz
# modelden sadece SAME veya DIFFERENT cevabı istiyoruz
ZERO_SHOT_PROMPT = (
    "Compare these two handwriting images and decide whether they were written "
    "by the same person. Focus on letter shapes, slant, spacing, and writing style. "
    "Do not decide only from the text content. "
    "Answer with exactly one word: SAME or DIFFERENT."
)

# model en fazla 32 token üretsin diye sınır koyuyoruz
MAX_TOKENS = 32


# gerekli python kutuphanelerinin bulunup bulunmadigini kontrol eder
def check_python_packages():
    # yüklenmesi gereken Python kütüphanelerini isimleriyle birlikte tutar
    packages = {
        "mlx": "mlx",
        "mlx_vlm": "mlx_vlm",
        "huggingface_hub": "huggingface_hub",
    }
    missing = []  # yuklu olmayan kutuphaneler

    # her kütüphaneyi ayrı ayrı kontrol eder
    for package_name, module_name in packages.items():
        # find_spec kütüphanenin bu Python ortamında bulunup bulunmadığına bakar
        installed = importlib.util.find_spec(module_name) is not None
        print(f"{package_name}: {'installed' if installed else 'missing'}")
        # kurulu olmayan kütüphaneleri eksik listesine ekler
        if not installed:
            missing.append(package_name)

    # kurulu olmayan kütüphaneleri geri döner
    return missing


# internet kullanmadan bilgisayardaki model dosyalarinin konumunu bulur
def find_local_model():
    try:
        # Hugging Face önbelleğinde modelin kayıtlı olup olmadığına bakar
        from huggingface_hub import snapshot_download

        # local_files_only internetten model indirilmesini engeller
        model_folder = snapshot_download(MODEL_ID, local_files_only=True)
        # bulunan model klasörünün yolunu geri döner
        return Path(model_folder)
    # model önbellekte yoksa veya klasör okunamıyorsa None döner
    except (ImportError, OSError, ValueError):
        return None


# modelin temel dosyalarini kontrol eder fakat yuklendigi anlamina gelmez
def check_model_files(model_folder):
    # model klasoru bulunamadiysa kontrol basarisiz olur
    if model_folder is None or not model_folder.is_dir():
        return False

    # modelin temel ayar dosyasi bulunmali
    if not (model_folder / "config.json").is_file():
        return False

    # bu qwen 4-bit modelinin iki agirlik dosyasi vardir
    expected_weights = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]

    # agirlik dosyalari mevcut ve bos degil mi diye kontrol eder
    for filename in expected_weights:
        weight_path = model_folder / filename
        if not weight_path.is_file() or weight_path.stat().st_size == 0:
            return False

    # bu modelin index dosyasi farkli parca isimleri gosterebildigi icin ona guvenmiyoruz
    # modelin gercekten yuklenebildigini ayrica load fonksiyonu ile test ediyoruz
    return True


# model calistirmadan once python ortamini ve model dosyalarini kontrol eder
def check_environment():
    print("\nQWEN ENVIRONMENT CHECK")
    # kullanılan Python sürümünü, işlemciyi ve model adını gösterir
    print("Python:", sys.version.split()[0])
    print("Architecture:", platform.machine())
    print("Model:", MODEL_ID)

    # önce kütüphaneleri kontrol eder, sonra yerel model klasörünü arar
    missing = check_python_packages()
    model_folder = find_local_model() if "huggingface_hub" not in missing else None
    # bulunan klasörde gerekli model dosyaları var mı diye bakar
    model_found = check_model_files(model_folder)

    print("Model files:", "found locally" if model_found else "not confirmed locally")
    # model bulunduğunda ve bulunamadığında farklı bilgi mesajları gösterir
    if model_found:
        print("Model folder:", model_folder)
        print("Note: Model loading has not been tested")
    else:
        print("Note: The model may be missing or incompletely downloaded")

    # Apple Silicon dışında bir işlemci varsa kullanıcıyı uyarır
    if platform.machine() != "arm64":
        print("Warning: MLX model inference requires a compatible Apple Silicon Mac")

    print("Original Database files were not modified")
    # kütüphaneler eksiksiz ve model dosyaları bulunduysa True döner
    return not missing and model_found


# genuine_pairs.csv icinden sadece ilk goruntu ciftini okur
def read_test_pair(project_folder):
    # deneme için önceden oluşturduğumuz genuine pair dosyasını kullanır
    pair_file = project_folder / "outputs" / "genuine_pairs.csv"
    if not pair_file.is_file():
        raise FileNotFoundError("Missing genuine_pairs.csv; run genuine_pairs.py first")

    # CSV dosyasını açar ve her satırı sütun isimleriyle okur
    with pair_file.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        # test için pair ID, iki görüntü yolu ve gerçek etiket gerekli
        required = {"pair_id", "image_1_path", "image_2_path", "ground_truth"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("genuine_pairs.csv has missing columns")
        # sadece ilk genuine pair satırını seçer
        pair = next(reader, None)

    # dosya boşsa veya seçilen çift genuine değilse test durur
    if pair is None:
        raise ValueError("genuine_pairs.csv has no pairs")
    if pair["ground_truth"] != "1":
        raise ValueError("The selected test pair is not labeled genuine")

    # seçilen çiftin bütün CSV bilgilerini geri döner
    return pair


# csv dosyasindaki goruntu yolunu Database klasorunde bulur
def get_image_path(project_folder, relative_path):
    # proje klasöründen orijinal Database yolunu bulur
    database_folder = (project_folder / "Database").resolve()
    # CSV içindeki göreli yolu tam dosya yoluna çevirir
    image_path = (database_folder / relative_path).resolve()

    # dataset disindaki herhangi bir dosyanin acilmasini engeller
    if not image_path.is_relative_to(database_folder):
        raise ValueError("Image path is outside the Database folder")
    # görüntü gerçekten bulunmuyorsa hata verir
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {relative_path}")

    # kontrol edilmiş görüntü yolunu geri döner
    return image_path


# qwen modelini yerel dosyalardan yukler ve bir kez bellekte tutar
class QwenWriterVerifier:
    # sınıf oluşturulurken model klasörünü ve henüz yüklenmemiş değerleri tutar
    def __init__(self, model_folder):
        # model dosyalarının bilgisayardaki konumu
        self.model_folder = model_folder
        self.model = None  # yuklenen qwen modeli
        self.processor = None  # goruntu ve metin girdilerini hazirlayan isleyici
        self.config = None  # modele ait ayarlar

    # modeli yalnizca ilk kullanimda yukler
    def load_model(self):
        # model daha önce yüklenmişse tekrar belleğe almaz
        if self.model is not None:
            return

        # MLX ile model yükleme ve model ayarlarını okuma fonksiyonları
        from mlx_vlm import load
        from mlx_vlm.utils import load_config

        print("Loading Qwen model from local files...")
        # model ve görüntüleri hazırlayan processor belleğe yüklenir
        self.model, self.processor = load(str(self.model_folder))
        # modelin config bilgileri ayrıca okunur
        self.config = load_config(str(self.model_folder))
        print("Qwen model loaded")

    # iki el yazisini ayni anda modele gonderir
    def verify_pair(self, image_1_path, image_2_path):
        # generate tahmin yapar, apply_chat_template prompt formatını hazırlar
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        # gerekirse modeli yükler ve görüntü yollarını liste hâline getirir
        self.load_model()
        if __package__:
            from .image_processing import prepare_image
        else:
            from image_processing import prepare_image
        images = [prepare_image(image_1_path), prepare_image(image_2_path)]

        # iki goruntu icin uygun qwen prompt formatini olusturur
        formatted_prompt = apply_chat_template(
            self.processor, self.config, ZERO_SHOT_PROMPT, num_images=2
        )

        # model iki görüntüyü ve soruyu kullanarak gerçek tahmin oluşturur
        # max_tokens cevap uzunluğunu sınırlar, temperature daha tutarlı cevaplar almaya yardımcı olur
        output = generate(
            self.model,
            self.processor,
            formatted_prompt,
            images,
            max_tokens=MAX_TOKENS,
            temperature=0.0,
            repetition_penalty=1.1,
            repetition_context_size=128,
            verbose=True,
        )

        # Log inference statistics without changing the prediction format.
        print("\n=== INFERENCE PERFORMANCE ===")
        print("Prompt tokens:", output.prompt_tokens)
        print("Generated tokens:", output.generation_tokens)
        print("Prompt tokens/s:", output.prompt_tps)
        print("Generation tokens/s:", output.generation_tps)
        print("Peak memory (GB):", output.peak_memory)
        print("Finish reason:", output.finish_reason)
        print("============================\n", flush=True)

        # modelin ürettiği metni alır
        response = output.text if hasattr(output, "text") else str(output)
        # baştaki ve sondaki boşlukları siler, cevabı büyük harfe çevirir
        answer = response.strip().upper()

        # SAME için 1, DIFFERENT için 0 değeri kullanıyoruz
        if answer == "SAME":
            prediction = 1
        elif answer == "DIFFERENT":
            prediction = 0
        else:
            # beklenmeyen cevapları yanlış etiketlemek yerine None olarak tutar
            prediction = None

        # tahmini ve modelin ham cevabını birlikte geri döner
        return {"prediction": prediction, "raw_response": response}


# onceki asamada olusturdugumuz tek bir genuine pair ile modeli test eder
def run_test(project_folder):
    # test başlamadan önce gerekli kütüphanelerin kurulu olduğundan emin olur
    missing = check_python_packages()
    if missing:
        raise RuntimeError("Missing Python packages: " + ", ".join(missing))

    # modelin yerel dosyaları bulunmuyorsa testi başlatmaz
    model_folder = find_local_model()
    if not check_model_files(model_folder):
        raise RuntimeError("Qwen model files are not available locally or are incomplete")

    # daha önce oluşturduğumuz ilk genuine çiftini okur
    pair = read_test_pair(project_folder)
    # CSV dosyasındaki iki görüntünün gerçek dosya yollarını bulur
    image_1_path = get_image_path(project_folder, pair["image_1_path"])
    image_2_path = get_image_path(project_folder, pair["image_2_path"])

    # Qwen doğrulayıcısını oluşturur ve iki görüntüyü modele gönderir
    verifier = QwenWriterVerifier(model_folder)
    result = verifier.verify_pair(image_1_path, image_2_path)

    # model cevabını gerçek etiketle birlikte terminalde gösterir
    print("\nQWEN SINGLE PAIR TEST COMPLETED")
    print("Pair ID:", pair["pair_id"])
    print("Ground truth:", pair["ground_truth"])
    print("Raw model response:", result["raw_response"])
    print("Prediction:", "unparsed" if result["prediction"] is None else result["prediction"])
    # tek bir çiftin sonucuyla modelin doğruluk oranı hesaplanamaz
    print("Note: One test does not measure model accuracy")
    print("Original Database files were not modified")


# terminalden check veya test islemlerini secmemizi saglar
def main():
    # terminalden --check veya --test seçeneğini almak için parser oluşturur
    parser = argparse.ArgumentParser(description="LVLM-Writer Qwen Model")
    # bu iki seçenekten aynı anda yalnızca biri kullanılabilir
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Check packages and local model files")
    mode.add_argument("--test", action="store_true", help="Run one genuine pair through Qwen")
    # kullanıcının terminalde seçtiği modu okur
    args = parser.parse_args()

    # dosyanın bulunduğu konumdan ana proje klasörüne ulaşır
    project_folder = Path(__file__).resolve().parent.parent

    # check sadece ortamı kontrol eder, test gerçek model tahminini çalıştırır
    try:
        if args.check:
            check_environment()
        else:
            run_test(project_folder)
    # beklenen hataları İngilizce hata mesajı olarak gösterir
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        raise SystemExit(f"ERROR: {error}") from error


if __name__ == "__main__":
    main()

