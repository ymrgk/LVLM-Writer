"""LVLM-Writer - Experiment Verification

Reads predictions.csv and calculates performance metrics for a zero-shot run.
Creates metrics.csv, confusion_matrix.csv, and verification_issues.csv.
Does not run Qwen or modify original Database images.

Run latest experiment: python experiments/verification.py
Run selected experiment: python experiments/verification.py --run outputs/experiments/RUN_FOLDER
"""

# önceki deney sonuçlarını okuyup accuracy FAR FRR ve confusion matrix oluşturur
# model yeniden çalıştırılmaz, sadece kayıtlı tahminler değerlendirilir

from pathlib import Path  # proje ve sonuç klasörlerinin yollarını bulmak için
import argparse  # terminalden deney klasörünü seçmek için
import csv  # tahmin dosyasını okumak ve metrikleri kaydetmek için
import sys  # excel_reports klasöründeki metrics dosyasını kullanmak için


# dosya experiments klasöründe olduğu için ana proje klasörünü bulur
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_FOLDER))

# performans metriklerinin hesaplandığı fonksiyonu kullanır
from excel_reports.metrics import calculate_metrics


# predictions csv dosyasında bulunması gereken sütunlar
REQUIRED_COLUMNS = {
    "pair_id", "pair_type", "ground_truth", "prediction", "result",
}

# oluşturulacak yeni csv dosyalarının sütunları
METRIC_COLUMNS = ["metric", "value"]
CONFUSION_COLUMNS = ["actual", "predicted_same", "predicted_different"]
ISSUE_COLUMNS = ["pair_id", "issue", "details"]


# csv dosyasını sütun adlarıyla birlikte okur
# gerekli sütunlardan biri eksikse hesaplamayı başlatmaz
def read_predictions(file_path):
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing predictions file: {file_path}")

    with file_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing prediction columns: " + ", ".join(sorted(missing)))

        return list(reader)


# rapor dosyalarını outputs içindeki deney klasörüne kaydeder
def write_csv(file_path, columns, rows):
    with file_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# kullanıcı bir klasör seçmezse en son oluşturulan deneyi bulur
def find_run_folder(project_folder, selected_run):
    experiments_folder = project_folder / "outputs" / "experiments"

    # --run verilmişse seçilen klasörün tam yolunu oluşturur
    if selected_run:
        run_folder = Path(selected_run).expanduser()
        if not run_folder.is_absolute():
            run_folder = project_folder / run_folder
        run_folder = run_folder.resolve()
    else:
        # yalnızca predictions.csv içeren deney klasörlerini listeler
        if not experiments_folder.is_dir():
            raise FileNotFoundError("Experiment results folder not found")

        runs = sorted(
            folder for folder in experiments_folder.iterdir()
            if folder.is_dir() and (folder / "predictions.csv").is_file()
        )
        if not runs:
            raise FileNotFoundError("No experiment predictions found")
        run_folder = runs[-1]

    # verilen yol klasör değilse hata verir
    if not run_folder.is_dir():
        raise FileNotFoundError(f"Experiment folder not found: {run_folder}")

    # sonuçları sadece proje içindeki deney klasörlerinde tutar
    if not run_folder.is_relative_to(experiments_folder.resolve()):
        raise ValueError("Run folder must be inside outputs/experiments")

    return run_folder


# oranları raporda dört basamakla kaydeder
# veri yoksa boş alan kullanır, yanlışlıkla sıfır yazmaz
def format_metric(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return value


# seçilen deneyin tahminlerini değerlendirir ve üç csv raporu oluşturur
def verify_experiment(run_folder):
    predictions_file = run_folder / "predictions.csv"
    rows = read_predictions(predictions_file)

    # gerçek etiketlerle model tahminlerini karşılaştırır
    metrics, confusion_rows, issues = calculate_metrics(rows)

    # metric isimleri ve değerlerini csv satırlarına dönüştürür
    metric_rows = [
        {"metric": name, "value": format_metric(value)}
        for name, value in metrics.items()
    ]

    # raporları bu deneye ait klasörde kaydeder
    write_csv(run_folder / "metrics.csv", METRIC_COLUMNS, metric_rows)
    write_csv(run_folder / "confusion_matrix.csv", CONFUSION_COLUMNS, confusion_rows)
    write_csv(run_folder / "verification_issues.csv", ISSUE_COLUMNS, issues)

    # terminalde oranları yüzde olarak gösterir
    print("\nEXPERIMENT VERIFICATION COMPLETED")
    print("Total pairs:", metrics["total_pairs"])
    print("Evaluated pairs:", metrics["evaluated_pairs"])
    print("Unparsed pairs:", metrics["unparsed_pairs"])
    print("Error pairs:", metrics["error_pairs"])
    print("Invalid rows:", metrics["invalid_rows"])
    print("True positives:", metrics["true_positive"])
    print("True negatives:", metrics["true_negative"])
    print("False positives:", metrics["false_positive"])
    print("False negatives:", metrics["false_negative"])

    for name in ("accuracy", "far", "frr", "coverage"):
        value = metrics[name]
        print(f"{name.upper()}: {value * 100:.2f}%" if value is not None else f"{name.upper()}: N/A")

    print("EER: not calculated (no threshold scores)")
    print("Output folder:", run_folder)
    print("Original Database files were not modified")


# terminalden deney klasörünü alır ve doğrulama işlemini başlatır
def main():
    parser = argparse.ArgumentParser(description="LVLM-Writer Experiment Verification")
    parser.add_argument("--run", help="Experiment folder relative to project or absolute path")
    args = parser.parse_args()

    try:
        run_folder = find_run_folder(PROJECT_FOLDER, args.run)
        verify_experiment(run_folder)
    except (FileNotFoundError, ValueError, KeyError, OSError) as error:
        raise SystemExit(f"ERROR: {error}") from error


if __name__ == "__main__":
    main()
