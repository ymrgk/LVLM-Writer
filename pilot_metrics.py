def safe_divide(a, b):

    if b == 0:
        return None

    return a / b


def metrics(records):

    TP = 0
    TN = 0
    FP = 0
    FN = 0

    uncertain = 0
    failed = 0

    uncertain_genuine = 0
    uncertain_impostor = 0

    failed_genuine = 0
    failed_impostor = 0

    for record in records:

        truth = record["ground_truth"]
        pred = record.get("predicted_decision")
        status = record.get("status")

        if status == "UNCERTAIN":

            uncertain += 1

            if truth == 1:
                uncertain_genuine += 1
            else:
                uncertain_impostor += 1

            continue

        if pred is None:

            failed += 1

            if truth == 1:
                failed_genuine += 1
            else:
                failed_impostor += 1

            continue

        if truth == 1 and pred == 1:
            TP += 1

        elif truth == 0 and pred == 0:
            TN += 1

        elif truth == 0 and pred == 1:
            FP += 1

        elif truth == 1 and pred == 0:
            FN += 1

    total = len(records)
    valid = TP + TN + FP + FN

    accuracy = safe_divide(TP + TN, valid)

    FAR = safe_divide(FP, FP + TN)

    FRR = safe_divide(FN, FN + TP)

    accuracy_all_attempts = safe_divide(
        TP + TN, total
    )

    coverage = safe_divide(valid, total)

    return {
        "total": total,
        "valid": valid,

        "uncertain": uncertain,
        "failed": failed,

        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN,

        "accuracy": accuracy,
        "FAR": FAR,
        "FRR": FRR,

        "accuracy_all_attempts": accuracy_all_attempts,
        "coverage": coverage,

        "uncertain_genuine": uncertain_genuine,
        "uncertain_impostor": uncertain_impostor,

        "failed_genuine": failed_genuine,
        "failed_impostor": failed_impostor
    }