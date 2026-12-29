"""LVLM-Writer - Experiment Report Generator

Creates a local HTML summary from saved zero-shot experiment CSV files.
Does not run Qwen or modify the original Database files.
Does not include private image paths or raw model responses in the report.

Run latest experiment: python excel_reports/report_generator.py
Run selected experiment: python excel_reports/report_generator.py --run outputs/experiments/RUN_FOLDER
"""

from pathlib import Path  # proje ve deney klasorlerinin yollarini bulmak icin
import argparse  # terminalden belirli bir deney klasoru secmek icin
import csv  # deney sonuclarini CSV dosyalarindan okumak icin
from html import escape  # metinleri HTML sayfasinda guvenli gostermek icin


# raporda kullanilacak CSV dosyalarini ve gerekli sutunlari tutar
REQUIRED_COLUMNS = {
    "summary.csv": {"metric", "value"},
    "metrics.csv": {"metric", "value"},
    "predictions.csv": {"pair_id", "pair_type", "ground_truth", "prediction", "result"},
    "verification_issues.csv": {"pair_id", "issue", "details"},
}

# raporda gosterecegimiz metriklerin isimleri
METRIC_NAMES = [
    ("total_pairs", "Total Pairs"),
    ("evaluated_pairs", "Evaluated Pairs"),
    ("unparsed_pairs", "Unparsed Pairs"),
    ("error_pairs", "Error Pairs"),
    ("invalid_rows", "Invalid Rows"),
]


# CSV dosyasini okur ve gerekli sutunlarin bulunup bulunmadigina bakar
def read_csv(file_path):
    if not file_path.is_file():
        raise FileNotFoundError(f"Required file not found: {file_path}")

    with file_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_COLUMNS[file_path.name] - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {file_path.name}: {', '.join(sorted(missing))}")
        return list(reader)


# metric ve value sutunlarini metrik adina gore bir sozluge cevirir
def make_metric_dict(rows):
    return {row["metric"]: row["value"] for row in rows}


# oranlari yuzde biciminde gosterir, bos degeri sifir saymaz
def format_percentage(value):
    if value is None or str(value).strip() == "":
        return "N/A"
    return f"{float(value) * 100:.2f}%"


# CSV icindeki 0 ve 1 etiketlerini okunabilir hale cevirir
def format_label(value):
    if value == "1":
        return "SAME"
    if value == "0":
        return "DIFFERENT"
    return "Unparsed"


# secilen deney klasorunu bulur, secim yoksa son deneyi kullanir
def find_run_folder(project_folder, selected_run):
    experiments_folder = (project_folder / "outputs" / "experiments").resolve()
    if not experiments_folder.is_dir():
        raise FileNotFoundError("Experiment results folder not found")

    if selected_run:
        run_folder = Path(selected_run).expanduser()
        if not run_folder.is_absolute():
            run_folder = project_folder / run_folder
        run_folder = run_folder.resolve()
    else:
        # predictions.csv bulunan deney klasorlerini isimlerine gore siralar
        folders = sorted(
            folder for folder in experiments_folder.iterdir()
            if folder.is_dir() and (folder / "predictions.csv").is_file()
        )
        if not folders:
            raise FileNotFoundError("No experiment predictions found")
        run_folder = folders[-1].resolve()

    # raporu yalnizca projenin deney klasorleri icin olusturur
    if not run_folder.is_dir():
        raise FileNotFoundError(f"Experiment folder not found: {run_folder}")
    if not run_folder.is_relative_to(experiments_folder):
        raise ValueError("Run folder must be inside outputs/experiments")
    return run_folder


# sayisal metrikleri tablo satirlarina donusturur
def make_metric_rows(metrics):
    rows = []
    for name, label in METRIC_NAMES:
        rows.append(f"<tr><th>{escape(label)}</th><td>{escape(str(metrics.get(name, 'N/A')))}</td></tr>")
    return "\n".join(rows)


# sadece pair ID ve tahmin bilgilerini kullanarak tablo olusturur
def make_prediction_rows(predictions):
    rows = []
    for item in predictions:
        # ozel goruntu yollari ve modelin ham cevaplari HTML raporuna eklenmez
        pair_id = escape(item["pair_id"])
        pair_type = escape(item["pair_type"])
        truth = escape(format_label(item["ground_truth"]))
        prediction = escape(format_label(item["prediction"]))
        result = escape(item["result"])
        rows.append(
            f"<tr><td>{pair_id}</td><td>{pair_type}</td>"
            f"<td>{truth}</td><td>{prediction}</td><td>{result}</td></tr>"
        )
    return "\n".join(rows)


# tek bir deney icin HTML performans raporu olusturur
def generate_report(run_folder):
    summary = make_metric_dict(read_csv(run_folder / "summary.csv"))
    metrics = make_metric_dict(read_csv(run_folder / "metrics.csv"))
    predictions = read_csv(run_folder / "predictions.csv")
    issues = read_csv(run_folder / "verification_issues.csv")

    # rapordaki metriklerin daha once verification asamasinda hesaplandigindan emin olur
    required_metrics = {"total_pairs", "evaluated_pairs", "accuracy", "far", "frr", "coverage",
                        "true_positive", "true_negative", "false_positive", "false_negative"}
    missing = required_metrics - set(metrics)
    if missing:
        raise ValueError("Missing performance metrics: " + ", ".join(sorted(missing)))

    if int(metrics["total_pairs"]) != len(predictions):
        raise ValueError("Prediction count does not match metrics.csv")

    # rapor icin deney kimligini ve model bilgilerini CSV dosyasindan alir
    run_id = escape(summary.get("run_id", run_folder.name))
    model_id = escape(summary.get("model_id", "Unknown"))
    prompt_name = escape(summary.get("prompt_name", "Unknown"))
    prompt_version = escape(summary.get("prompt_version", "Unknown"))
    prompt_id = escape(summary.get("prompt_id", "Not recorded (legacy run)"))
    prompt_technique = escape(summary.get("prompt_technique", ""))
    input_format = escape(summary.get("input_format", "Not recorded (legacy run)"))

    # hesaplanan oranlarin yuzde olarak gorunmesini saglar
    accuracy = format_percentage(metrics["accuracy"])
    far = format_percentage(metrics["far"])
    frr = format_percentage(metrics["frr"])
    coverage = format_percentage(metrics["coverage"])

    tp = int(metrics["true_positive"])
    tn = int(metrics["true_negative"])
    fp = int(metrics["false_positive"])
    fn = int(metrics["false_negative"])

    metric_rows = make_metric_rows(metrics)
    prediction_rows = make_prediction_rows(predictions)

    # EER icin guvenilir sayisal skor olmadigindan hesaplama sonucu gostermiyoruz
    eer_note = "Not calculated (no threshold scores)"

    # tasarim icin sadece yerel HTML ve CSS kullaniyoruz
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LVLM-Writer | Zero-Shot Experiment Report</title>
  <style>
    :root {{ color-scheme: light; }}
    * {{ box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            margin: 0; background: #f3f6fa; color: #17283a; line-height: 1.5; }}
    main {{ max-width: 1040px; margin: 0 auto; padding: 36px 20px 60px; }}
    h1 {{ margin: 0 0 4px; font-size: 30px; }}
    h2 {{ font-size: 19px; margin: 0 0 15px; }}
    .subtitle {{ color: #56718a; margin: 0 0 24px; }}
    .panel {{ background: white; border: 1px solid #dbe4ef; border-radius: 12px;
              padding: 22px; margin-top: 20px; overflow-x: auto; }}
    .cards {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
    .card {{ border: 1px solid #dbe4ef; border-radius: 10px; padding: 14px; background: #fafcff; }}
    .card .label {{ color: #56718a; font-size: 13px; }}
    .card .value {{ font-size: 25px; font-weight: 750; margin-top: 5px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e6edf5; text-align: left; }}
    th {{ color: #314a66; font-weight: 650; }}
    .note {{ color: #50647b; font-size: 14px; }}
    .matrix th, .matrix td {{ text-align: center; }}
    .matrix th:first-child {{ text-align: left; }}
    @media (max-width: 700px) {{ .cards {{ grid-template-columns: repeat(2, 1fr); }} }}
  </style>
</head>
<body>
<main>
  <h1>LVLM-Writer</h1>
  <p class="subtitle">Zero-Shot Experiment Report</p>
  <section class="panel">
    <h2>Experiment Information</h2>
    <table>
      <tr><th>Run ID</th><td>{run_id}</td></tr>
      <tr><th>Model</th><td>{model_id}</td></tr>
      <tr><th>Prompt</th><td>{prompt_name}</td></tr>
      <tr><th>Prompt Version</th><td>{prompt_version}</td></tr>
      <tr><th>Prompt ID</th><td>{prompt_id}</td></tr>
      <tr><th>Prompt Technique</th><td>{prompt_technique}</td></tr>
      <tr><th>Input Format</th><td>{input_format}</td></tr>
    </table>
  </section>
  <section class="panel">
    <h2>Performance</h2>
    <div class="cards">
      <div class="card"><div class="label">Accuracy</div><div class="value">{accuracy}</div></div>
      <div class="card"><div class="label">FAR</div><div class="value">{far}</div></div>
      <div class="card"><div class="label">FRR</div><div class="value">{frr}</div></div>
      <div class="card"><div class="label">Coverage</div><div class="value">{coverage}</div></div>
    </div>
    <p class="note">EER: {eer_note}</p>
    <p class="note">These results describe only this experiment. Small development tests do not establish general model performance.</p>
  </section>
  <section class="panel">
    <h2>Experiment Counts</h2>
    <table>{metric_rows}</table>
  </section>
  <section class="panel">
    <h2>Confusion Matrix</h2>
    <table class="matrix">
      <tr><th>Actual Class</th><th>Predicted SAME</th><th>Predicted DIFFERENT</th></tr>
      <tr><th>Genuine</th><td>{tp}</td><td>{fn}</td></tr>
      <tr><th>Impostor</th><td>{fp}</td><td>{tn}</td></tr>
    </table>
  </section>
  <section class="panel">
    <h2>Predictions ({len(predictions)} pairs)</h2>
    <table>
      <tr><th>Pair ID</th><th>Pair Type</th><th>Ground Truth</th><th>Prediction</th><th>Result</th></tr>
      {prediction_rows}
    </table>
  </section>
  <section class="panel">
    <h2>Verification Issues</h2>
    <p>{len(issues)} issue(s) found. Full details remain in verification_issues.csv.</p>
    <p class="note">This HTML report does not include original images, image paths, or raw model responses.</p>
  </section>
</main>
</body>
</html>"""

    report_file = run_folder / "LVLM_Writer_Experiment_Report.html"
    report_file.write_text(html, encoding="utf-8")
    return report_file, len(predictions), len(issues)


# terminalden deney klasorunu alir ve rapor olusturma islemini baslatir
def main():
    parser = argparse.ArgumentParser(description="LVLM-Writer Experiment Report Generator")
    parser.add_argument("--run", help="Experiment folder relative to project or absolute path")
    args = parser.parse_args()

    project_folder = Path(__file__).resolve().parent.parent
    try:
        run_folder = find_run_folder(project_folder, args.run)
        report_file, pair_count, issue_count = generate_report(run_folder)
    except (FileNotFoundError, ValueError, KeyError, OSError) as error:
        raise SystemExit(f"ERROR: {error}") from error

    print("\nEXPERIMENT HTML REPORT COMPLETED")
    print("Experiment folder:", run_folder)
    print("Pairs in report:", pair_count)
    print("Verification issues:", issue_count)
    print("HTML report:", report_file)
    print("Original Database files were not modified")


if __name__ == "__main__":
    main()
