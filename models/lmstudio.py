"""LVLM-Writer - Additional Local Model Connections"""

import base64
import http.client
import json
import os

from io import BytesIO
from PIL import Image, ImageOps

from models.qwen import MODEL_ID

from prompting.zero_shot import (
    get_zero_shot_prompt,
    parse_zero_shot_response,
    PROMPT_VERSION
)

from prompting.cot import (
    COT_PROMPT,
    COT_PROMPT_VERSION,
    parse_cot_response
)

from prompting.detailed_cot import (
    DETAILED_COT_PROMPT,
    DETAILED_COT_PROMPT_VERSION,
    parse_detailed_cot_response
)


# Yağmur'un mevcut MLX modeli korunur.
# LM Studio üzerinden çalıştırdığımız modeller listeye eklenir.
MODEL_OPTIONS = {
    "qwen": "Qwen3-VL-8B-Instruct-4bit (MLX)",
    "qwen25": "Qwen2.5-VL-7B-Instruct (LM Studio)",
    "qwen35": "Qwen3.5-9B (LM Studio)",
}


# Modellerin API bağlantısında ve deney kayıtlarında
# kullanılacak gerçek model kimlikleri.
MODEL_IDS = {
    "qwen": MODEL_ID,
    "qwen25": "qwen2.5-vl-7b-instruct",
    "qwen35": "qwen_qwen3.5-9b",
}


# Araştırmacının arayüzden seçebileceği prompting stratejileri.
# Yağmur'un standart zero-shot promptu korunur.
# İki farklı CoT stratejisi eklenir.
PROMPT_OPTIONS = {
    "zero_shot": "Standard Zero-shot",
    "zero_shot_cot": "Zero-shot CoT",
    "zero_shot_detailed_cot": "Detailed Zero-shot CoT",
}


# Seçilen prompting stratejisinin prompt metnini,
# cevap ayrıştırıcısını, sürümünü ve token sınırını belirler.
def get_prompt_settings(prompt_choice):

    strategies = {
        "zero_shot": (
            get_zero_shot_prompt(),
            parse_zero_shot_response,
            PROMPT_VERSION,
            32
        ),

        "zero_shot_cot": (
            COT_PROMPT,
            parse_cot_response,
            COT_PROMPT_VERSION,
            2048
        ),

        "zero_shot_detailed_cot": (
            DETAILED_COT_PROMPT,
            parse_detailed_cot_response,
            DETAILED_COT_PROMPT_VERSION,
            2048
        ),
    }

    # Tanımlanmamış bir prompting stratejisi kullanılmasını engeller.
    if prompt_choice not in strategies:
        raise ValueError("Unsupported prompting strategy")

    return strategies[prompt_choice]


# Deney sonuçlarında kullanılan gerçek modelin,
# prompting stratejisinin ve prompt sürümünün kaydedilmesini sağlar.
def model_metadata(model_choice, prompt_choice):

    if model_choice not in MODEL_IDS:
        raise ValueError("Invalid model")

    _, _, version, _ = get_prompt_settings(prompt_choice)

    return {
        "model_id": MODEL_IDS[model_choice],
        "prompt_name": prompt_choice,
        "prompt_version": version,
    }


# Görüntüyü LM Studio API üzerinden gönderilebilecek
# formata dönüştürür.
def image_payload(path):

    with Image.open(path) as source:

        # Görüntünün EXIF yön bilgisini düzeltir.
        rgba = ImageOps.exif_transpose(source).convert("RGBA")

        # Şeffaf görüntüler için beyaz arka plan oluşturur.
        clean = Image.new("RGB", rgba.size, "white")
        clean.paste(rgba, mask=rgba.getchannel("A"))

        # Orijinal görüntüyü değiştirmeden bellekte PNG oluşturur.
        buffer = BytesIO()
        clean.save(buffer, format="PNG")

    # Görüntüyü Base64 formatına dönüştürür.
    # Dosya adı, dosya yolu ve orijinal metadata modele gönderilmez.
    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/png;base64," + encoded
        }
    }


# Sadece kendi bilgisayarımızdaki LM Studio sunucusuna bağlanır.
# Dataset görüntüleri harici bir sunucuya gönderilmez.
def api(endpoint, payload=None):

    connection = http.client.HTTPConnection(
        "127.0.0.1",
        1234,
        timeout=600
    )

    # LM Studio API veri aktarımı için JSON formatını kullanır.
    # Bu, modelin cevabının JSON olması gerektiği anlamına gelmez.
    headers = {
        "Content-Type": "application/json"
    }

    # LM Studio için API anahtarı tanımlanmışsa kullanır.
    if os.getenv("LM_STUDIO_API_KEY"):
        headers["Authorization"] = (
            "Bearer " + os.environ["LM_STUDIO_API_KEY"]
        )

    try:

        # Model listesi için GET,
        # model tahmini için POST isteği gönderir.
        connection.request(
            "GET" if payload is None else "POST",
            "/v1/" + endpoint,
            body=None if payload is None else json.dumps(
                payload
            ).encode("utf-8"),
            headers=headers,
        )

        response = connection.getresponse()

        # Sunucudan başarısız cevap gelirse tahmin oluşturmaz.
        if response.status != 200:
            raise RuntimeError(
                f"LM Studio HTTP {response.status}"
            )

        return json.load(response)

    finally:

        # İşlem tamamlandığında veya hata oluştuğunda bağlantıyı kapatır.
        connection.close()


# LM Studio üzerinden çalışan modeller için doğrulama sınıfı.
# Yağmur'un QwenWriterVerifier sınıfından bağımsız çalışır.
class LMStudioWriterVerifier:

    # Araştırmacının seçtiği modeli ve prompting stratejisini saklar.
    def __init__(self, model_id, prompt_choice):

        if model_id not in (
            MODEL_IDS["qwen25"],
            MODEL_IDS["qwen35"]
        ):
            raise ValueError("Unsupported LM Studio model")

        if prompt_choice not in PROMPT_OPTIONS:
            raise ValueError("Unsupported prompt")

        self.model_id = model_id
        self.prompt_choice = prompt_choice


    # Seçilen modelin LM Studio API üzerinden
    # erişilebilir olup olmadığını kontrol eder.
    def load_model(self):

        models = api("models").get("data", [])

        # Seçilen model mevcut değilse deneyi başlatmaz.
        if not any(
            item.get("id") == self.model_id
            for item in models
        ):
            raise RuntimeError(
                f"Model unavailable in LM Studio: {self.model_id}"
            )


    # İki el yazısı görüntüsünü tek API isteğiyle karşılaştırır.
    def verify_pair(self, image_1_path, image_2_path):

        # Arayüzden seçilen prompting stratejisinin
        # metnini, parser fonksiyonunu ve token sınırını alır.
        prompt, parser, _, max_tokens = get_prompt_settings(
            self.prompt_choice
        )

        # Qwen3.5 thinking modunda cevap vermeden önce token harcayabilir.
        # Yalnızca bu model için geçici olarak daha geniş bir sınır kullan.
        # Qwen2.5 ve MLX modellerinin mevcut sınırları değişmez.
        if self.model_id == MODEL_IDS["qwen35"]:
            max_tokens = max(max_tokens, 4096)

        # Modele yalnızca iki görüntü ve seçilen prompt gönderilir.
        # Gerçek yazar kimliği, ground truth veya pair ID gönderilmez.
        response = api("chat/completions", {
            "model": self.model_id,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
            "messages": [{
                "role": "user",
                "content": [
                    image_payload(image_1_path),
                    image_payload(image_2_path),
                    {
                        "type": "text",
                        "text": prompt
                    },
                ],
            }],
        })

        # Deneyde yanlış modelin kullanılmasını engellemek için
        # sunucunun döndürdüğü model kimliğini kontrol eder.
        if response.get("model") != self.model_id:
            raise RuntimeError(
                "LM Studio returned a different model ID"
            )

        # Modelin oluşturduğu metin cevabını alır.
        choice = response["choices"][0]
        message = choice["message"]
        raw = message.get("content")

        # Qwen3.5 boş veya yarım cevap döndürürse sebebini inceleyebilmek
        # için yalnızca teknik bilgileri terminalde gösterir.
        # Modelin düşünme metni ve görüntüler yazdırılmaz.
        if self.model_id == MODEL_IDS["qwen35"]:
            usage = response.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            reasoning = message.get("reasoning_content") or message.get("reasoning")

            print(
                f"[LM Studio] model={self.model_id}, "
                f"prompt={self.prompt_choice}, "
                f"finish_reason={choice.get('finish_reason')}, "
                f"max_tokens={max_tokens}, "
                f"completion_tokens={usage.get('completion_tokens')}, "
                f"reasoning_tokens={details.get('reasoning_tokens')}, "
                f"has_reasoning={bool(reasoning)}, "
                f"content_chars={len(raw.strip()) if isinstance(raw, str) else 0}",
                flush=True
            )

        if not isinstance(raw, str):
            raise ValueError("Missing model response text")

        prediction = None

        # Model cevabı normal şekilde tamamlandıysa
        # seçilen prompting stratejisinin parser fonksiyonunu kullanır.
        # Yarım kalan cevaplardan zorla tahmin üretmez.
        if choice.get("finish_reason") == "stop":
            prediction = parser(raw)

        # SAME = 1
        # DIFFERENT = 0
        # UNKNOWN, UNCERTAIN veya geçersiz cevap = None

        # Yağmur'un mevcut CSV ve Excel kayıt yapısıyla
        # uyumlu sonuç formatını döndürür.
        return {
            "prediction": prediction,
            "raw_response": raw
        }


# Yağmur'un mevcut MLX modeline CoT desteği ekleyen sınıf.
# Orijinal QwenWriterVerifier sınıfını değiştirmez.
class MLXCoTVerifier:

    # Mevcut MLX modelini ve seçilen prompting stratejisini saklar.
    # Böylece aynı model farklı promptlarla kullanılabilir.
    def __init__(
        self,
        base_verifier,
        prompt_choice="zero_shot_cot"
    ):

        if prompt_choice not in PROMPT_OPTIONS:
            raise ValueError("Unsupported prompting strategy")

        self.base = base_verifier
        self.prompt_choice = prompt_choice


    # Yağmur'un mevcut model yükleme fonksiyonunu kullanır.
    # Model zaten bellekteyse yeniden yüklenmez.
    def load_model(self):

        self.base.load_model()


    # MLX modelini kullanarak iki el yazısı görüntüsünü karşılaştırır.
    def verify_pair(self, image_1_path, image_2_path):

        # MLX kütüphaneleri yalnızca Mac modeli seçildiğinde yüklenir.
        # Böylece Windows üzerinde LM Studio kullanırken
        # MLX kütüphanelerine ihtiyaç duyulmaz.
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        self.load_model()

        # Seçilen prompting stratejisinin ayarlarını alır.
        prompt_text, parser, _, max_tokens = get_prompt_settings(
            self.prompt_choice
        )

        # Promptu iki görüntüyle birlikte MLX modelinin
        # kullanabileceği formata dönüştürür.
        prompt = apply_chat_template(
            self.base.processor,
            self.base.config,
            prompt_text,
            num_images=2
        )

        # Model iki görüntüyü ve seçilen promptu kullanarak
        # gerçek tahminini oluşturur.
        output = generate(
            self.base.model,
            self.base.processor,
            prompt,
            [
                str(image_1_path),
                str(image_2_path)
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            verbose=False,
        )

        # Modelin ürettiği orijinal metin cevabını alır.
        raw = (
            output.text
            if hasattr(output, "text")
            else str(output)
        )

        # Seçilen parser ile metin cevabını 1, 0 veya None
        # şeklinde sayısal tahmine dönüştürür.
        prediction = parser(raw)

        # Modelin ham cevabı Excel'deki raw_response alanında,
        # sayısal kararı ise prediction alanında saklanabilir.
        return {
            "prediction": prediction,
            "raw_response": raw
        }
