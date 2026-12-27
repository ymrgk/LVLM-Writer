"""LVLM-Writer - Additional report analysis"""

import csv
import json
import re
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from excel_reports.excel_manager import export_excel
from excel_reports.report_generator import generate_report


# Skor aralıkları çakışmaz.
# 0 ve 100 dahil bütün tam sayıları kapsar.
BINS = [
    (0, 20),
    (21, 40),
    (41, 60),
    (61, 80),
    (81, 100)
]


# Kayıtlı model cevabından açıkça verilen karar,
# açıklama ve similarity skorunu okur.
# Model yeniden çalıştırılmaz ve eksik skorlar tahmin edilmez.
def extract_fields(raw):

    text = (raw or "").strip()

    # Markdown kod bloğu varsa dışındaki işaretleri kaldırır.
    fenced = re.fullmatch(
        r"```(?:json|text)?[ \t]*\r?\n(.*?)\r?\n```",
        text,
        re.I | re.S
    )

    if fenced:
        text = fenced.group(1).strip()

    # Model JSON formatında cevap vermişse alanları doğrudan okur.
    if text.startswith("{"):

        try:
            data = json.loads(text)

        except ValueError:
            return None, None, ""

        if not isinstance(data, dict):
            return None, None, ""

        label = data.get("decision")
        score = data.get("similarity")

        explanation = data.get(
            "explanation",
            data.get("reason", "")
        )

    else:

        # Düz metin cevaplarındaki gereksiz boş satırları kaldırır.
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        label = lines[-1] if lines else ""

        if label.lower().startswith("decision:"):
            label = label.split(":", 1)[1].strip()

        # Yalnızca açıkça belirtilmiş similarity skorunu alır.
        matches = re.findall(
            r"^\s*Similarity:\s*([0-9]{1,3})[ \t]*$",
            text,
            re.I | re.M
        )

        score = int(matches[0]) if len(matches) == 1 else None

        # Normal CoT için Reason, Detailed CoT için Explanation
        # alanını okuyabilir.
        match = re.search(
            r"^(?:Explanation|Reason):[ \t]*(.*?)(?=\n\s*(?:Similarity|Decision):|\Z)",
            text,
            re.I | re.M | re.S
        )

        explanation = match.group(1).strip() if match else ""

    prediction = {
        "SAME": 1,
        "DIFFERENT": 0
    }.get(str(label).strip().upper())

    # 0-100 aralığında olmayan veya geçersiz skorları kabul etmez.
    if type(score) is not int or not 0 <= score <= 100:
        score = None

    if not isinstance(explanation, str):
        explanation = ""

    return prediction, score, explanation.strip()


# Yalnızca geçerli ve kaydedilmiş sayısal tahminlerin skorları
# similarity dağılımına dahil edilir.
# Unparsed ve Error cevaplar metriklere sonradan eklenmez.
def collect_analysis(run_folder):

    with (run_folder / "predictions.csv").open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    details = []

    counts = {
        "genuine": [0] * len(BINS),
        "impostor": [0] * len(BINS)
    }

    missing = {
        "genuine": 0,
        "impostor": 0
    }

    seen = set()

    for row in rows:

        prediction, score, explanation = extract_fields(
            row.get("raw_response")
        )

        kind = row.get("pair_type")
        truth = row.get("ground_truth")
        saved = row.get("prediction")
        pair_id = row.get("pair_id", "")

        # Ham cevaptaki kararın kaydedilen tahminle
        # tutarlı olup olmadığını kontrol eder.
        valid = (
            bool(pair_id)
            and pair_id not in seen
            and kind in counts
            and truth == ("1" if kind == "genuine" else "0")
            and saved in ("0", "1")
            and row.get("result") == (
                "correct" if truth == saved else "incorrect"
            )
            and prediction is not None
            and str(prediction) == saved
        )

        seen.add(pair_id)

        if not valid:
            score = None

        # Geçerli skorları genuine ve impostor olarak ayrı gruplar.
        if kind in counts:

            if score is None:
                missing[kind] += 1

            else:

                for index, (low, high) in enumerate(BINS):

                    if low <= score <= high:
                        counts[kind][index] += 1
                        break

        details.append(
            (pair_id, score, explanation)
        )

    return details, counts, missing


# Orijinal Excel sayfaları korunur.
# Yalnızca yeni sütunlar ve similarity dağılım sayfası eklenir.
def enhance_excel(path, details, counts, missing):

    from openpyxl import load_workbook
    from openpyxl.chart import BarChart, Reference
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    workbook = load_workbook(path)

    sheet = workbook["Predictions"]

    # Mevcut sütunları silmeden tablonun sonuna yeni alanlar ekler.
    start = sheet.max_column + 1

    for col, title in [
        (start, "Similarity (0-100)"),
        (start + 1, "AI Explanation")
    ]:

        cell = sheet.cell(1, col, title)

        cell.font = Font(
            bold=True,
            color="FFFFFF"
        )

        cell.fill = PatternFill(
            "solid",
            fgColor="314A66"
        )

        sheet.column_dimensions[cell.column_letter].width = (
            24 if col == start else 80
        )

    # Her pair için modelin ürettiği skor ve açıklamayı kaydeder.
    for index, (_, score, explanation) in enumerate(
        details,
        start=2
    ):

        sheet.cell(
            index,
            start,
            score if score is not None else "N/A"
        )

        text = (
            ILLEGAL_CHARACTERS_RE.sub("", explanation)[:32767]
            or "N/A"
        )

        cell = sheet.cell(
            index,
            start + 1,
            text
        )

        # Modelin ürettiği metnin Excel formülü olarak
        # çalıştırılmasını engeller.
        cell.data_type = "s"

        cell.alignment = Alignment(
            wrap_text=True,
            vertical="top"
        )

        sheet.row_dimensions[index].height = 45

    # Confusion Matrix sayfası zaten mevcut.
    # Doğrulanmış TP, TN, FP ve FN değerlerini değiştirmez.
    matrix = workbook["Confusion Matrix"]

    # Doğru tahminleri yeşil renkle gösterir.
    for address in ("B2", "C3"):

        matrix[address].fill = PatternFill(
            "solid",
            fgColor="DCFCE7"
        )

    # Yanlış tahminleri kırmızı renkle gösterir.
    for address in ("C2", "B3"):

        matrix[address].fill = PatternFill(
            "solid",
            fgColor="FEE2E2"
        )

    matrix.column_dimensions["B"].width = 24
    matrix.column_dimensions["C"].width = 24

    matrix["A5"] = (
        "Only evaluated binary predictions are included."
    )

    # Similarity skorlarının dağılımı için ayrı Excel sayfası oluşturur.
    distribution = workbook.create_sheet(
        "Similarity Distribution"
    )

    distribution.append([
        "Score range",
        "Genuine",
        "Impostor"
    ])

    for index, (low, high) in enumerate(BINS):

        distribution.append([
            f"{low}-{high}",
            counts["genuine"][index],
            counts["impostor"][index]
        ])

    # Kaç geçerli skor bulunduğunu ayrıca gösterir.
    distribution.append([
        "Valid scores",
        sum(counts["genuine"]),
        sum(counts["impostor"])
    ])

    distribution.append([
        "No eligible score",
        missing["genuine"],
        missing["impostor"]
    ])

    distribution.append([
        "Scores are uncalibrated model estimates, not probabilities."
    ])

    distribution.append([
        "Unparsed, errors and missing/invalid scores are excluded from the chart."
    ])

    for cell in distribution[1]:

        cell.font = Font(
            bold=True,
            color="FFFFFF"
        )

        cell.fill = PatternFill(
            "solid",
            fgColor="314A66"
        )

    for col in ("A", "B", "C"):
        distribution.column_dimensions[col].width = 24

    distribution.freeze_panes = "A2"

    # Geçerli similarity değerleri varsa Excel grafiği oluşturur.
    if sum(map(sum, counts.values())):

        chart = BarChart()

        chart.title = "Similarity Distribution"

        chart.x_axis.title = (
            "Model-estimated similarity"
        )

        chart.y_axis.title = "Number of pairs"

        chart.add_data(
            Reference(
                distribution,
                min_col=2,
                max_col=3,
                min_row=1,
                max_row=6
            ),
            titles_from_data=True
        )

        chart.set_categories(
            Reference(
                distribution,
                min_col=1,
                min_row=2,
                max_row=6
            )
        )

        chart.width = 22
        chart.height = 12

        distribution.add_chart(
            chart,
            "E2"
        )

    else:

        # Standard Zero-shot gibi skor üretmeyen deneylerde
        # yanıltıcı bir grafik oluşturmaz.
        distribution["E2"] = (
            "No eligible similarity scores for this run."
        )

    workbook.save(path)
    workbook.close()


# İndirilen HTML raporuna similarity dağılımını ekler.
# Ana web sitesine herhangi bir grafik eklemez.
# HTML raporunun gizliliğini korumak için ham cevaplar ve
# detaylı AI açıklamaları yalnızca Excel'de kalır.
def enhance_html(path, details, counts, missing):

    total = sum(map(sum, counts.values()))

    largest = max(
        [1] + counts["genuine"] + counts["impostor"]
    )

    rows = []

    for index, (low, high) in enumerate(BINS):

        cells = []

        for kind, color in (
            ("genuine", "#4782b0"),
            ("impostor", "#b97850")
        ):

            n = counts[kind][index]

            cells.append(
                f'<td>{n}<div style="background:{color};'
                f'height:8px;width:{100*n/largest:.1f}%">'
                f'</div></td>'
            )

        rows.append(
            f'<tr><th>{low}-{high}</th>'
            f'{"".join(cells)}</tr>'
        )

    # HTML raporunda yalnızca pair kimliği ve similarity skoru gösterilir.
    score_rows = "".join(
        f'<tr><td>{escape(pair_id)}</td>'
        f'<td>{score if score is not None else "N/A"}</td></tr>'
        for pair_id, score, _ in details
    )

    section = f"""
    <section class="panel">

        <h2>Similarity Distribution</h2>

        <p class="note">
            Uncalibrated model estimates;
            only eligible binary predictions
            with valid scores are included.
        </p>

        <p>
            Valid scores: {total}.
            No eligible score: {sum(missing.values())}.
        </p>

        <table>

            <tr>
                <th>Score range</th>
                <th>Genuine</th>
                <th>Impostor</th>
            </tr>

            {''.join(rows)}

        </table>

        {"<p>No eligible similarity scores for this run.</p>" if not total else ""}

        <h2 style="margin-top:20px">
            Pair Similarity Scores
        </h2>

        <table>

            <tr>
                <th>Pair ID</th>
                <th>Model-estimated similarity (0-100)</th>
            </tr>

            {score_rows}

        </table>

        <p class="note">
            Detailed AI explanations are available
            in the private Excel report.
        </p>

    </section>
    """

    html = path.read_text(
        encoding="utf-8"
    )

    if "</main>" not in html:

        raise ValueError(
            "Original HTML report structure not found"
        )

    # Yeni bölümü mevcut HTML raporunun sonuna ekler.
    path.write_text(
        html.replace(
            "</main>",
            section + "\n</main>",
            1
        ),
        encoding="utf-8"
    )


# Mevcut rapor modüllerini çalıştırır ve yeni analizleri ekler.
# Geçici klasör kullanarak başarısız rapor üretiminin
# eski raporları yarım bırakmasını engeller.
def generate_extended_reports(run_folder):

    run_folder = Path(run_folder)

    details, counts, missing = collect_analysis(
        run_folder
    )

    with TemporaryDirectory(dir=run_folder) as folder:

        from shutil import copy2

        temp = Path(folder)

        # Orijinal deney dosyaları değiştirilmez.
        for name in (
            "predictions.csv",
            "summary.csv",
            "metrics.csv",
            "confusion_matrix.csv",
            "verification_issues.csv"
        ):

            copy2(
                run_folder / name,
                temp / name
            )

        # Önce mevcut Excel ve HTML raporları oluşturulur.
        excel_path = export_excel(temp)

        html_path, _, _ = generate_report(temp)

        # Daha sonra yeni analizler raporlara eklenir.
        enhance_excel(
            excel_path,
            details,
            counts,
            missing
        )

        enhance_html(
            html_path,
            details,
            counts,
            missing
        )

        # Tamamlanan raporlar deney klasörüne taşınır.
        excel_path.replace(
            run_folder / excel_path.name
        )

        html_path.replace(
            run_folder / html_path.name
        )