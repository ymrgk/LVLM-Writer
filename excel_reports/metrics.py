"""LVLM-Writer - Performance Metrics

Calculates accuracy, FAR, FRR, and a confusion matrix from zero-shot predictions.
Does not run a model or change original Database files.

Used by: python experiments/verification.py
"""

# deney sonuçlarındaki doğru ve yanlış tahminlerden performans metriklerini hesaplar
# ground truth 1 genuine, 0 impostor anlamına gelir


# genuine ve impostor çiftlerinin beklenen gerçek etiketlerini tutar
PAIR_LABELS = {
    "genuine": "1",
    "impostor": "0",
}


# FAR impostor çiftlerin yanlışlıkla SAME olarak kabul edilme oranıdır
# FRR genuine çiftlerin yanlışlıkla DIFFERENT olarak reddedilme oranıdır


def calculate_rate(numerator, denominator):
    # payda sıfırsa yanlış bir oran göstermek yerine boş değer döndürür
    if denominator == 0:
        return None

    return numerator / denominator


def calculate_metrics(prediction_rows):
    # her görüntü çiftinin etiketini ve model tahminini kontrol eder
    # hatalı ve yorumlanamayan cevapları doğru veya yanlış tahmine dahil etmez
    tp = 0  # genuine olup SAME tahmin edilen çiftler
    tn = 0  # impostor olup DIFFERENT tahmin edilen çiftler
    fp = 0  # impostor olup SAME tahmin edilen çiftler
    fn = 0  # genuine olup DIFFERENT tahmin edilen çiftler

    unparsed = 0  # modelin SAME veya DIFFERENT cevabı vermediği çiftler
    errors = 0  # model çalışırken hata oluşan çiftler
    invalid = 0  # hatalı etiket veya tutarsız sonuç içeren kayıtlar
    issues = []  # kontrol sırasında bulunan sorunlar
    seen_pairs = set()  # aynı pair id değerinin tekrarını engeller

    for row in prediction_rows:
        pair_id = (row.get("pair_id") or "").strip()
        pair_type = (row.get("pair_type") or "").strip().lower()
        ground_truth = (row.get("ground_truth") or "").strip()
        prediction = (row.get("prediction") or "").strip()
        result = (row.get("result") or "").strip().lower()

        # pair id eksikse veya tekrar ediyorsa bu kaydı hesaplamaya almaz
        if not pair_id or pair_id in seen_pairs:
            invalid += 1
            issues.append({
                "pair_id": pair_id,
                "issue": "duplicate_or_missing_pair_id",
                "details": "Pair ID is empty or appears more than once",
            })
            continue
        seen_pairs.add(pair_id)

        # pair türü ve gerçek etiket birbiriyle uyumlu olmalı
        if pair_type not in PAIR_LABELS or ground_truth != PAIR_LABELS.get(pair_type):
            invalid += 1
            issues.append({
                "pair_id": pair_id,
                "issue": "invalid_ground_truth",
                "details": "Pair type and ground truth do not match",
            })
            continue

        # model hata verdiyse bu çiftin sonucunu ayrı sayar
        if result == "error":
            errors += 1
            continue

        # model cevabı yorumlanamadıysa bu çifti oranlara dahil etmez
        if result == "unparsed":
            unparsed += 1
            continue

        # sonuç durumları correct veya incorrect dışında bir değer olmamalı
        if prediction not in ("0", "1") or result not in ("correct", "incorrect"):
            invalid += 1
            issues.append({
                "pair_id": pair_id,
                "issue": "invalid_prediction",
                "details": "Prediction must be 0 or 1 with a valid result status",
            })
            continue

        # kayıtlı result ile ground truth ve prediction karşılaştırması aynı olmalı
        expected_result = "correct" if prediction == ground_truth else "incorrect"
        if result != expected_result:
            invalid += 1
            issues.append({
                "pair_id": pair_id,
                "issue": "result_mismatch",
                "details": "Saved result does not match ground truth and prediction",
            })
            continue

        # gerçek ve tahmin edilen etiketlere göre confusion matrix sayıları artar
        if ground_truth == "1" and prediction == "1":
            tp += 1
        elif ground_truth == "1" and prediction == "0":
            fn += 1
        elif ground_truth == "0" and prediction == "1":
            fp += 1
        else:
            tn += 1

    evaluated = tp + tn + fp + fn  # geçerli sayısal tahmin sayısı
    total = len(prediction_rows)  # dosyadaki toplam pair kaydı

    # accuracy sadece değerlendirilebilen tahminler üzerinden hesaplanır
    accuracy = calculate_rate(tp + tn, evaluated)
    far = calculate_rate(fp, fp + tn)
    frr = calculate_rate(fn, fn + tp)
    coverage = calculate_rate(evaluated, total)

    metrics = {
        "total_pairs": total,
        "evaluated_pairs": evaluated,
        "unparsed_pairs": unparsed,
        "error_pairs": errors,
        "invalid_rows": invalid,
        "genuine_evaluated": tp + fn,
        "impostor_evaluated": tn + fp,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": accuracy,
        "far": far,
        "frr": frr,
        "coverage": coverage,
        "eer": None,  # sayısal skorlar olmadığı için EER hesaplanmıyor
    }

    # confusion matrix satırlarında gerçek sınıf ve tahmin sayılarını tutar
    confusion_rows = [
        {"actual": "genuine", "predicted_same": tp, "predicted_different": fn},
        {"actual": "impostor", "predicted_same": fp, "predicted_different": tn},
    ]

    return metrics, confusion_rows, issues
