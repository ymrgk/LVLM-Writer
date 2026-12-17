"""LVLM-Writer - Zero-Shot Prompt

Prepares the zero-shot prompt for writer verification.
Converts the model's SAME or DIFFERENT response into a prediction.
Does not read or modify the original Database files.

Run: python prompting/zero_shot.py
"""

# iki el yazısı görüntüsünü karşılaştırmak için kullanacağımız zero-shot prompt
# modele örnek cevap veya gerçek etiket vermiyoruz


# promptun adı ve sürümü deney sonuçlarında kullanılabilir
PROMPT_NAME = "zero_shot"
PROMPT_VERSION = "1.0"

# qwen modelini ilk test ederken kullandığımız soruyu burada saklıyoruz
ZERO_SHOT_PROMPT = (
    "Compare these two handwriting images and decide whether they were written "
    "by the same person. Focus on letter shapes, slant, spacing, and writing style. "
    "Do not decide only from the text content. "
    "Answer with exactly one word: SAME or DIFFERENT."
)

# modelin verebileceği iki geçerli cevabın sayısal karşılıkları
PREDICTION_LABELS = {
    "SAME": 1,
    "DIFFERENT": 0,
}


# iki görüntüyle birlikte modele gönderilecek promptu geri döndürür
def get_zero_shot_prompt():
    return ZERO_SHOT_PROMPT


# modelin metin cevabını 1 veya 0 olarak değerlendirir
def parse_zero_shot_response(response):
    # cevap metin değilse tahmin oluşturmayız
    if not isinstance(response, str):
        return None

    # cevabın başındaki ve sonundaki boşlukları siler büyük harfe çevirir
    answer = response.strip().upper()

    # sadece SAME ve DIFFERENT cevaplarını kabul eder
    # beklenmeyen bir cevap gelirse None geri döner
    return PREDICTION_LABELS.get(answer)


# model çalıştırmadan promptu ve cevap dönüşümünü kontrol eder
def main():
    # gerçek el yazısı görüntüsü veya model kullanmadan küçük bir kontrol yapar
    print("\nZERO-SHOT PROMPT CHECK")
    print("Prompt name:", PROMPT_NAME)
    print("Prompt version:", PROMPT_VERSION)
    print("Prompt:", get_zero_shot_prompt())

    # iki geçerli cevap ile beklenmeyen bir cevabın sonucunu gösterir
    print("SAME prediction:", parse_zero_shot_response("SAME"))
    print("DIFFERENT prediction:", parse_zero_shot_response(" DIFFERENT "))
    print("Unknown prediction:", parse_zero_shot_response("UNKNOWN"))
    print("Original Database files were not modified")


if __name__ == "__main__":
    main()
