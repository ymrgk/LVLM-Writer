"""LVLM-Writer - Additional Local Model Connections"""

import base64
import http.client
import json
import os
import time

from io import BytesIO
from models.image_processing import prepare_image, ORIGINAL_INPUT, INPUT_FORMATS

from models.qwen import MODEL_ID

from prompting.registry import (
    PROMPTS, LEGACY_IDS, FAST_PROMPT_IDS, get_prompt, get_prompt_options,
    prompt_metadata, resolve_prompt_id,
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
PROMPT_OPTIONS = get_prompt_options()


# Existing callers keep receiving: text, parser, version, max_tokens.
def get_prompt_settings(prompt_choice):
    spec = get_prompt(prompt_choice)
    return (
        spec["text"], spec["parser"], spec["version"], spec["max_tokens"]
    )


def model_metadata(model_choice, prompt_choice):
    if model_choice not in MODEL_IDS:
        raise ValueError("Invalid model")
    return {
        "model_id": MODEL_IDS[model_choice],
        **prompt_metadata(prompt_choice),
    }


# Görüntüyü LM Studio API üzerinden gönderilebilecek
# formata dönüştürür.
def image_payload(path, input_format=ORIGINAL_INPUT):

    clean = prepare_image(path, input_format)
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
def api(endpoint, payload=None, *, timeout=600):

    connection = http.client.HTTPConnection(
        "127.0.0.1",
        1234,
        timeout=timeout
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
    def __init__(self, model_id, prompt_choice, input_format=ORIGINAL_INPUT):

        if model_id not in (
            MODEL_IDS["qwen25"],
            MODEL_IDS["qwen35"]
        ):
            raise ValueError("Unsupported LM Studio model")

        if prompt_choice not in PROMPT_OPTIONS and prompt_choice not in LEGACY_IDS:
            raise ValueError("Unsupported prompt")

        if input_format not in INPUT_FORMATS:
            raise ValueError("Unsupported input format")
        self.input_format = input_format
        self.model_id = model_id
        self.prompt_choice = resolve_prompt_id(prompt_choice)


    # Seçilen modelin LM Studio API üzerinden
    # erişilebilir olup olmadığını kontrol eder.
    def load_model(self):

        models = api("models", timeout=15).get("data", [])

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
        if self.model_id == MODEL_IDS["qwen35"] and self.prompt_choice not in FAST_PROMPT_IDS:
            max_tokens = max(max_tokens, 4096)

        # Modele yalnızca iki görüntü ve seçilen prompt gönderilir.
        # Gerçek yazar kimliği, ground truth veya pair ID gönderilmez.
        start = time.perf_counter()
        response = api("chat/completions", {
            "model": self.model_id,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
            "messages": [{
                "role": "user",
                "content": [
                    image_payload(image_1_path, self.input_format),
                    image_payload(image_2_path, self.input_format),
                    {
                        "type": "text",
                        "text": prompt
                    },
                ],
            }],
        }, timeout=120 if self.prompt_choice in FAST_PROMPT_IDS else 600)
        print(f"[INFERENCE] {self.model_id} {self.prompt_choice}: "
              f"{time.perf_counter() - start:.2f}s", flush=True)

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


# The existing MLX model can run any registered prompt without reloading.
# Original QwenWriterVerifier remains unchanged.
class MLXPromptVerifier:

    # Mevcut MLX modelini ve seçilen prompting stratejisini saklar.
    # Böylece aynı model farklı promptlarla kullanılabilir.
    def __init__(
        self,
        base_verifier,
        prompt_choice="zero_shot_cot",
        input_format=ORIGINAL_INPUT
    ):

        if prompt_choice not in PROMPT_OPTIONS and prompt_choice not in LEGACY_IDS:
            raise ValueError("Unsupported prompting strategy")

        if input_format not in INPUT_FORMATS:
            raise ValueError("Unsupported input format")
        self.input_format = input_format
        self.base = base_verifier
        self.prompt_choice = resolve_prompt_id(prompt_choice)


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
        start = time.perf_counter()
        output = generate(
            self.base.model,
            self.base.processor,
            prompt,
            [
                prepare_image(image_1_path, self.input_format),
                prepare_image(image_2_path, self.input_format)
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            repetition_penalty=1.1,
            repetition_context_size=128,
            verbose=False,
        )

        # Log inference statistics without changing the prediction format.
        print("\n=== INFERENCE PERFORMANCE ===")
        print("Prompt tokens:", getattr(output, "prompt_tokens", "N/A"))
        print("Generated tokens:", getattr(output, "generation_tokens", "N/A"))
        print("Prompt tokens/s:", getattr(output, "prompt_tps", "N/A"))
        print("Generation tokens/s:", getattr(output, "generation_tps", "N/A"))
        print("Peak memory (GB):", getattr(output, "peak_memory", "N/A"))
        print("Finish reason:", getattr(output, "finish_reason", "N/A"))
        print("Elapsed seconds:", round(time.perf_counter() - start, 3))
        print("============================\n", flush=True)

        # Modelin ürettiği orijinal metin cevabını alır.
        raw = (
            output.text
            if hasattr(output, "text")
            else str(output)
        )

        # Seçilen parser ile metin cevabını 1, 0 veya None
        # şeklinde sayısal tahmine dönüştürür.
        prediction = (None if getattr(output, "finish_reason", None) in ("length", "max_tokens")
                      else parser(raw))

        # Modelin ham cevabı Excel'deki raw_response alanında,
        # sayısal kararı ise prediction alanında saklanabilir.
        return {
            "prediction": prediction,
            "raw_response": raw
        }


# Compatibility for older imports.
MLXCoTVerifier = MLXPromptVerifier
