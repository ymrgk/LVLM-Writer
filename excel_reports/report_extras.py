"""LVLM-Writer - Extended Experiment Reports

Adds similarity scores, AI explanations and similarity distributions
to existing experiment reports.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from html import escape

import csv
import json
import re
import shutil

from openpyxl import load_workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.layout import Layout, ManualLayout
from openpyxl.chart.data_source import (
    AxDataSource,
    StrRef,
    StrData,
    StrVal,
)

from openpyxl.styles import (
    Font,
    PatternFill,
    Alignment,
    Border,
    Side,
)

from openpyxl.utils import get_column_letter
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from excel_reports.excel_manager import export_excel
from excel_reports.report_generator import generate_report
from prompting.detailed_cot import parse_detailed_cot_response


# Mevcut rapor dosyalarinin isimleri.
EXCEL_NAME = "LVLM_Writer_Zero_Shot_Report.xlsx"
HTML_NAME = "LVLM_Writer_Experiment_Report.html"


# Rapor icin gereken CSV dosyalari.
REPORT_INPUT_FILES = [
    "predictions.csv",
    "summary.csv",
    "metrics.csv",
    "confusion_matrix.csv",
    "verification_issues.csv",
]


# Similarity Distribution skor araliklari.
SCORE_RANGES = [
    ("0-20", 0, 20),
    ("21-40", 21, 40),
    ("41-60", 41, 60),
    ("61-80", 61, 80),
    ("81-100", 81, 100),
]


# Excel renkleri.
HEADER_COLOR = "304B63"
WHITE_COLOR = "FFFFFF"
GREEN_COLOR = "E2F0D9"
RED_COLOR = "FCE4D6"
LIGHT_BLUE = "EDF3F9"
GENUINE_COLOR = "4472C4"
IMPOSTOR_COLOR = "C0504D"
BORDER_COLOR = "D9E2EC"
TEXT_COLOR = "304B63"


# =========================================================
# READ PREDICTIONS
# =========================================================

def read_prediction_rows(run_folder):

    file_path = Path(run_folder) / "predictions.csv"

    with file_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


# =========================================================
# RESPONSE PARSING
# =========================================================

# Model kararini ortak formata cevirir.
def normalize_decision(value):

    if value is None or isinstance(value, bool):
        return None

    value = str(value).strip().upper()
    value = value.strip(" .")

    if value in (
        "1",
        "SAME",
        "SAME WRITER",
        "SAME WRITERS"
    ):
        return 1

    if value in (
        "0",
        "DIFFERENT",
        "DIFFERENT WRITER",
        "DIFFERENT WRITERS"
    ):
        return 0

    return None


# Modelin urettigi similarity score degerini kontrol eder.
def normalize_score(value):

    if value is None or isinstance(value, bool):
        return None

    value = str(value).strip()

    match = re.fullmatch(
        r"(\d{1,3})(?:\s*(?:/100|%))?",
        value
    )

    if not match:
        return None

    score = int(match.group(1))

    if 0 <= score <= 100:
        return score

    return None


# JSON veya metin formatindaki model cevabini okur.
def extract_fields(raw_response):

    fields = {
        "decision": None,
        "similarity_score": None,
        "explanation": "",
    }

    if not raw_response:
        return fields

    response = str(raw_response).strip()

    # JSON veya text code fence temizlenir.
    response = re.sub(
        r"^```(?:json|text)?\s*",
        "",
        response,
        flags=re.IGNORECASE
    )

    response = re.sub(
        r"\s*```$",
        "",
        response
    )

    # -----------------------------------------------------
    # JSON RESPONSE
    # -----------------------------------------------------

    try:
        data = json.loads(response)

    except (ValueError, TypeError):
        data = None

    if isinstance(data, dict):

        normalized = {}

        for key, value in data.items():

            key = re.sub(
                r"[^a-z0-9]+",
                "_",
                str(key).lower()
            ).strip("_")

            normalized[key] = value

        for key in ("decision", "prediction"):

            if key in normalized:

                fields["decision"] = normalize_decision(
                    normalized[key]
                )

                break

        for key in (
            "similarity_score",
            "similarity_score_0_100",
            "similarity"
        ):

            if key in normalized:

                fields["similarity_score"] = normalize_score(
                    normalized[key]
                )

                break

        for key in (
            "explanation",
            "ai_explanation",
            "reason",
            "reasoning"
        ):

            value = normalized.get(key)

            if isinstance(value, str) and value.strip():

                fields["explanation"] = value.strip()

                break

        return fields

    # -----------------------------------------------------
    # TEXT RESPONSE
    # -----------------------------------------------------

    text = response.replace("**", "")

    # Detailed CoT alanlari ayni satirda veya ayri satirlarda olabilir.
    # Verification parserinin kabul ettigi format raporda da okunur.
    detailed_match = re.fullmatch(
        r"Explanation:\s*(.+?)\s+"
        r"Similarity:\s*([0-9]{1,3}|N/A)\.?\s+"
        r"Decision:\s*(SAME|DIFFERENT|UNKNOWN)",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    if detailed_match:

        # Karar ve skor, verification parserinin kurallarina gore
        # gecerli olmadan raporda kullanilmaz.
        prediction = parse_detailed_cot_response(text)

        if prediction in (0, 1):

            fields["decision"] = prediction

            fields["similarity_score"] = normalize_score(
                detailed_match.group(2)
            )

            fields["explanation"] = detailed_match.group(1).strip()

        return fields

    # Eski deneylerin ve diger promptlarin metin formati korunur.
    decision_matches = re.findall(
        r"^\s*(?:Decision|Prediction)"
        r"\s*:\s*([^\r\n]+)",
        text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    if decision_matches:

        fields["decision"] = normalize_decision(
            decision_matches[-1]
        )

    else:

        fields["decision"] = normalize_decision(text)

    # Similarity score bilgisini okur.
    score_matches = re.findall(
        r"^\s*Similarity(?:\s+Score)?"
        r"(?:\s*\([^)]*\))?"
        r"\s*:\s*([^\r\n]+)",
        text,
        flags=re.IGNORECASE | re.MULTILINE
    )

    if score_matches:

        fields["similarity_score"] = normalize_score(
            score_matches[-1]
        )

    # Explanation veya Reason bilgisini okur.
    explanation_matches = re.findall(
        r"^\s*(?:AI Explanation|Explanation|Reason|Reasoning)"
        r"\s*:\s*(.*?)"
        r"(?=^\s*(?:Decision|Prediction|Similarity(?:\s+Score)?"
        r"(?:\s*\([^)]*\))?|Image A|Image B|"
        r"Differences|Similarities|Observations A|Observations B)"
        r"\s*:|\Z)",
        text,
        flags=(
            re.IGNORECASE
            | re.MULTILINE
            | re.DOTALL
        )
    )

    if explanation_matches:

        fields["explanation"] = (
            explanation_matches[-1].strip()
        )

    return fields


# =========================================================
# VALIDATION
# =========================================================

# Prediction kaydinin gecerli olup olmadigini kontrol eder.
def valid_prediction_row(row):

    prediction = normalize_decision(
        row.get("prediction")
    )

    ground_truth = normalize_decision(
        row.get("ground_truth")
    )

    pair_type = str(
        row.get("pair_type", "")
    ).strip().lower()

    result = str(
        row.get("result", "")
    ).strip().lower()

    if prediction not in (0, 1):
        return False

    if ground_truth not in (0, 1):
        return False

    if result not in ("correct", "incorrect"):
        return False

    expected_type = (
        "genuine"
        if ground_truth == 1
        else "impostor"
    )

    if pair_type != expected_type:
        return False

    expected_result = (
        "correct"
        if prediction == ground_truth
        else "incorrect"
    )

    if result != expected_result:
        return False

    return True


# =========================================================
# COLLECT CREATIVITY ANALYSIS
# =========================================================

# Butun prompting stratejilerinden skor ve aciklama toplar.
def collect_analysis(rows):

    analysis = []

    for row in rows:

        original_prediction = normalize_decision(
            row.get("prediction")
        )

        original_response = row.get(
            "raw_response",
            ""
        )

        supplementary_response = row.get(
            "analysis_response",
            ""
        )

        analysis_source = row.get(
            "analysis_source",
            ""
        )

        analysis_status = row.get(
            "analysis_status",
            ""
        )

        eligible = valid_prediction_row(row)

        score = None
        explanation = ""
        supplementary_used = False

        original_fields = extract_fields(
            original_response
        )

        supplementary_fields = extract_fields(
            supplementary_response
        )

        # Ek analiz cevabi varsa skor ve aciklama okunur.
        # Karar uyusmazligi gecerli skorun silinmesine
        # neden olmaz.
        if (
            eligible
            and analysis_source == "supplementary"
            and analysis_status in (
                "completed",
                "decision_disagreement"
            )
            and supplementary_response
        ):

            supplementary_prediction = (
                supplementary_fields["decision"]
            )

            stored_prediction = normalize_decision(
                row.get("analysis_prediction")
            )

            if (
                supplementary_prediction in (0, 1)
                and stored_prediction == supplementary_prediction
            ):

                score = supplementary_fields[
                    "similarity_score"
                ]

                explanation = supplementary_fields[
                    "explanation"
                ]

                supplementary_used = (
                    score is not None
                    or bool(explanation)
                )

        # Detailed CoT ve eski deney kayitlari desteklenir.
        if not supplementary_used and eligible:

            if (
                original_fields["decision"]
                == original_prediction
            ):

                score = original_fields[
                    "similarity_score"
                ]

                explanation = original_fields[
                    "explanation"
                ]

        # Gecersiz prediction kayitlari icin
        # yapay skor olusturulmaz.
        if not eligible:

            score = None
            explanation = ""

        # Rapor icin sadece gerekli bilgiler tutulur.
        analysis.append({

            "pair_id": row.get(
                "pair_id",
                ""
            ),

            "pair_type": str(
                row.get("pair_type", "")
            ).strip().lower(),

            "prediction": original_prediction,

            "similarity_score": score,

            "explanation": explanation,

            "eligible": eligible,
        })

    return analysis


# =========================================================
# SIMILARITY DISTRIBUTION
# =========================================================

def calculate_distribution(analysis):

    distribution = {

        name: {
            "genuine": 0,
            "impostor": 0
        }

        for name, lower, upper in SCORE_RANGES
    }

    valid_scores = {
        "genuine": 0,
        "impostor": 0
    }

    missing_scores = {
        "genuine": 0,
        "impostor": 0
    }

    excluded = {
        "genuine": 0,
        "impostor": 0
    }

    for item in analysis:

        group = item["pair_type"]

        if group not in (
            "genuine",
            "impostor"
        ):
            continue

        if not item["eligible"]:

            excluded[group] += 1

            continue

        score = item["similarity_score"]

        if score is None:

            missing_scores[group] += 1

            continue

        valid_scores[group] += 1

        # Skor uygun araliga eklenir.
        for name, lower, upper in SCORE_RANGES:

            if lower <= score <= upper:

                distribution[name][group] += 1

                break

    return (
        distribution,
        valid_scores,
        missing_scores,
        excluded
    )


# =========================================================
# EXCEL FORMATTING
# =========================================================

# Model cevabinin Excel formulu olarak yorumlanmasini engeller.
def set_text_cell(cell, value):

    value = ILLEGAL_CHARACTERS_RE.sub(
        "",
        str(value or "")
    )

    cell.value = value[:32767]
    cell.data_type = "s"


# Sutun basligi tasarimi.
def style_header(cell):

    cell.fill = PatternFill(
        fill_type="solid",
        fgColor=HEADER_COLOR
    )

    cell.font = Font(
        bold=True,
        color=WHITE_COLOR
    )

    cell.alignment = Alignment(
        horizontal="center",
        vertical="center",
        wrap_text=True
    )


# Tablo hucrelerinin kenarliklarini ayarlar.
def style_table_cell(cell):

    thin = Side(
        style="thin",
        color=BORDER_COLOR
    )

    cell.border = Border(
        left=thin,
        right=thin,
        top=thin,
        bottom=thin
    )

    cell.alignment = Alignment(
        vertical="center"
    )


# =========================================================
# PREDICTIONS SHEET
# =========================================================

# Predictions sayfasina sadece similarity score
# ve AI explanation sutunlari eklenir.
def extend_predictions_sheet(workbook, analysis):

    sheet = workbook["Predictions"]

    first_column = sheet.max_column + 1

    headers = [
        "Similarity Score (0-100)",
        "AI Explanation",
    ]

    for offset, header in enumerate(headers):

        cell = sheet.cell(
            row=1,
            column=first_column + offset,
            value=header
        )

        style_header(cell)

    for row_number, item in enumerate(
        analysis,
        start=2
    ):

        # -------------------------------------------------
        # SIMILARITY SCORE
        # -------------------------------------------------

        score_cell = sheet.cell(
            row=row_number,
            column=first_column
        )

        if item["similarity_score"] is not None:

            score_cell.value = item[
                "similarity_score"
            ]

            score_cell.number_format = "0"

        else:

            score_cell.value = None

        score_cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

        # -------------------------------------------------
        # AI EXPLANATION
        # -------------------------------------------------

        explanation_cell = sheet.cell(
            row=row_number,
            column=first_column + 1
        )

        set_text_cell(
            explanation_cell,
            item["explanation"]
        )

        explanation_cell.alignment = Alignment(
            wrap_text=True,
            vertical="center"
        )

        # Aciklama uzunluguna gore satir yuksekligi.
        explanation_length = len(
            item["explanation"]
        )

        estimated_lines = max(
            1,
            (explanation_length + 95) // 96
        )

        row_height = min(
            180,
            max(
                35,
                estimated_lines * 18
            )
        )

        sheet.row_dimensions[row_number].height = max(
            sheet.row_dimensions[row_number].height or 15,
            row_height
        )

    # Similarity Score sutun genisligi.
    sheet.column_dimensions[
        get_column_letter(first_column)
    ].width = 28

    # AI Explanation sutun genisligi.
    sheet.column_dimensions[
        get_column_letter(first_column + 1)
    ].width = 100

    sheet.row_dimensions[1].height = 30

    sheet.auto_filter.ref = sheet.dimensions

    sheet.freeze_panes = "A2"


# =========================================================
# CONFUSION MATRIX
# =========================================================

def style_confusion_matrix(workbook):

    if "Confusion Matrix" not in workbook.sheetnames:

        return

    sheet = workbook["Confusion Matrix"]

    for cell in sheet[1]:

        style_header(cell)

    # True Positive
    sheet["B2"].fill = PatternFill(
        fill_type="solid",
        fgColor=GREEN_COLOR
    )

    # False Negative
    sheet["C2"].fill = PatternFill(
        fill_type="solid",
        fgColor=RED_COLOR
    )

    # False Positive
    sheet["B3"].fill = PatternFill(
        fill_type="solid",
        fgColor=RED_COLOR
    )

    # True Negative
    sheet["C3"].fill = PatternFill(
        fill_type="solid",
        fgColor=GREEN_COLOR
    )


# =========================================================
# SIMILARITY DISTRIBUTION SHEET
# =========================================================

# Aciklamalari birlestirilmis hucrelerde gosterir.
# Yazilarin grafigin arkasinda kalmasini engeller.
def write_distribution_note(
    sheet,
    row_number,
    message
):

    sheet.merge_cells(
        start_row=row_number,
        start_column=1,
        end_row=row_number,
        end_column=8
    )

    cell = sheet.cell(
        row=row_number,
        column=1
    )

    cell.value = message

    cell.font = Font(
        size=11,
        color=TEXT_COLOR
    )

    cell.alignment = Alignment(
        vertical="center",
        wrap_text=True
    )

    sheet.row_dimensions[row_number].height = 30


# Similarity Distribution tablosunu ve grafigini olusturur.
def create_distribution_sheet(workbook, analysis):

    sheet_name = "Similarity Distribution"

    if sheet_name in workbook.sheetnames:

        del workbook[sheet_name]

    sheet = workbook.create_sheet(
        sheet_name
    )

    (
        distribution,
        valid_scores,
        missing_scores,
        excluded
    ) = calculate_distribution(analysis)

    # -----------------------------------------------------
    # TABLE
    # -----------------------------------------------------

    sheet.append([
        "Score range",
        "Genuine",
        "Impostor"
    ])

    for name, lower, upper in SCORE_RANGES:

        sheet.append([
            name,
            distribution[name]["genuine"],
            distribution[name]["impostor"]
        ])

    sheet.append([
        "Valid scores",
        valid_scores["genuine"],
        valid_scores["impostor"]
    ])

    sheet.append([
        "No eligible score",
        missing_scores["genuine"],
        missing_scores["impostor"]
    ])

    sheet.append([
        "Excluded predictions",
        excluded["genuine"],
        excluded["impostor"]
    ])

    # Tablo bicimlendirmesi.
    for cell in sheet[1]:

        style_header(cell)

    sheet.row_dimensions[1].height = 28

    for row_number in range(2, 10):

        sheet.row_dimensions[row_number].height = 22

        for column_number in range(1, 4):

            cell = sheet.cell(
                row=row_number,
                column=column_number
            )

            style_table_cell(cell)

            if column_number in (2, 3):

                cell.alignment = Alignment(
                    horizontal="center",
                    vertical="center"
                )

            if row_number >= 7:

                cell.font = Font(
                    bold=True,
                    color=TEXT_COLOR
                )

                cell.fill = PatternFill(
                    fill_type="solid",
                    fgColor=LIGHT_BLUE
                )

    # Sutun genislikleri.
    sheet.column_dimensions["A"].width = 30
    sheet.column_dimensions["B"].width = 18
    sheet.column_dimensions["C"].width = 18

    for column in ("D", "E", "F", "G", "H"):

        sheet.column_dimensions[column].width = 12

    # -----------------------------------------------------
    # NOTES
    # -----------------------------------------------------

    write_distribution_note(
        sheet,
        11,
        "Scores are uncalibrated model estimates, not probabilities."
    )

    write_distribution_note(
        sheet,
        12,
        "Missing or invalid scores and invalid predictions "
        "are excluded from the chart."
    )

    write_distribution_note(
        sheet,
        13,
        "Scores and explanations may be generated by a separate "
        "analysis and do not modify verification results."
    )

    # -----------------------------------------------------
    # CHART
    # -----------------------------------------------------

    if sum(valid_scores.values()) == 0:

        write_distribution_note(
            sheet,
            15,
            "No eligible similarity scores for this run."
        )

        return

    # Grafik basligi tablo ve aciklamalarin altinda.
    sheet.merge_cells("A15:H15")

    sheet["A15"] = "Similarity Distribution"

    sheet["A15"].font = Font(
        size=16,
        bold=True,
        color=TEXT_COLOR
    )

    sheet.row_dimensions[15].height = 28

    # Eksen basliklari grafik disinda gosterilir.
    sheet.merge_cells("A16:H16")

    sheet["A16"] = (
        "Horizontal axis: Similarity score (0-100) | "
        "Vertical axis: Number of pairs"
    )

    sheet["A16"].font = Font(
        size=11,
        color=TEXT_COLOR
    )

    sheet["A16"].alignment = Alignment(
        wrap_text=True,
        vertical="center"
    )

    sheet.row_dimensions[16].height = 28

    chart = BarChart()

    chart.type = "col"
    chart.grouping = "clustered"
    chart.overlap = 0

    # Basliklar grafik disina tasindigi icin
    # grafik icindeki yazilar birbirine girmez.
    chart.title = None
    chart.x_axis.title = None
    chart.y_axis.title = None

    chart.x_axis.delete = False
    chart.y_axis.delete = False

    chart.x_axis.tickLblPos = "low"
    chart.y_axis.tickLblPos = "nextTo"

    chart.y_axis.scaling.min = 0

    maximum_count = max(

        [
            count

            for values in distribution.values()

            for count in values.values()
        ] + [1]
    )

    if maximum_count <= 10:

        chart.y_axis.majorUnit = 1

    chart.gapWidth = 100

    # Grafik boyutlari cm cinsindendir.
    chart.width = 24
    chart.height = 13

    # Legend sag tarafta ayri alan kullanir.
    chart.legend.position = "r"
    chart.legend.overlay = False

    # Grafik icindeki plot alanini ayarlar.
    chart.layout = Layout(

        manualLayout=ManualLayout(

            layoutTarget="inner",

            xMode="edge",
            yMode="edge",

            wMode="factor",
            hMode="factor",

            x=0.10,
            y=0.10,

            w=0.70,
            h=0.75
        )
    )

    # Yalnizca similarity score araliklari grafige eklenir.
    data = Reference(
        sheet,
        min_col=2,
        max_col=3,
        min_row=1,
        max_row=6
    )

    categories = Reference(
        sheet,
        min_col=1,
        min_row=2,
        max_row=6
    )

    chart.add_data(
        data,
        titles_from_data=True
    )

    chart.set_categories(categories)

    # Skor araliklari metin olarak saklanir.
    category_labels = [
        name
        for name, lower, upper in SCORE_RANGES
    ]

    for series in chart.series:

        series.cat = AxDataSource(

            strRef=StrRef(

                f="'Similarity Distribution'!$A$2:$A$6",

                strCache=StrData(

                    ptCount=len(category_labels),

                    pt=[

                        StrVal(
                            idx=index,
                            v=label
                        )

                        for index, label in enumerate(
                            category_labels
                        )
                    ]
                )
            )
        )

    # Genuine rengi.
    chart.series[0].graphicalProperties.solidFill = (
        GENUINE_COLOR
    )

    chart.series[0].graphicalProperties.line.noFill = True

    # Impostor rengi.
    chart.series[1].graphicalProperties.solidFill = (
        IMPOSTOR_COLOR
    )

    chart.series[1].graphicalProperties.line.noFill = True

    # Grafik tablo ve aciklamalarin altinda bulunur.
    sheet.add_chart(
        chart,
        "A17"
    )


# =========================================================
# ENHANCE EXCEL
# =========================================================

def enhance_excel(excel_path, analysis):

    workbook = load_workbook(
        excel_path
    )

    try:

        extend_predictions_sheet(
            workbook,
            analysis
        )

        style_confusion_matrix(
            workbook
        )

        create_distribution_sheet(
            workbook,
            analysis
        )

        if "Overview" in workbook.sheetnames:

            workbook["Overview"]["A1"] = (
                "LVLM-WRITER | EXPERIMENT REPORT"
            )

        workbook.save(
            excel_path
        )

    finally:

        workbook.close()


# =========================================================
# ENHANCE HTML REPORT
# =========================================================

def enhance_html(html_path, analysis):

    html_path = Path(html_path)

    content = html_path.read_text(
        encoding="utf-8"
    )

    (
        distribution,
        valid_scores,
        missing_scores,
        excluded
    ) = calculate_distribution(analysis)

    maximum_count = max(

        [
            count

            for values in distribution.values()

            for count in values.values()
        ] + [1]
    )

    distribution_rows = []

    for name, lower, upper in SCORE_RANGES:

        genuine_count = distribution[name]["genuine"]

        impostor_count = distribution[name]["impostor"]

        genuine_width = (
            genuine_count / maximum_count * 100
        )

        impostor_width = (
            impostor_count / maximum_count * 100
        )

        distribution_rows.append(

            f"""
            <tr>

                <td>{escape(name)}</td>

                <td>

                    <div style="
                        background:#4472C4;
                        width:{genuine_width:.2f}%;
                        height:14px;
                        border-radius:3px;
                    "></div>

                    {genuine_count}

                </td>

                <td>

                    <div style="
                        background:#C0504D;
                        width:{impostor_width:.2f}%;
                        height:14px;
                        border-radius:3px;
                    "></div>

                    {impostor_count}

                </td>

            </tr>
            """
        )

    score_rows = []

    for item in analysis:

        score = item["similarity_score"]

        score_text = (
            str(score)
            if score is not None
            else "N/A"
        )

        score_rows.append(

            f"""
            <tr>

                <td>
                    {escape(str(item["pair_id"]))}
                </td>

                <td>
                    {escape(item["pair_type"])}
                </td>

                <td>
                    {escape(score_text)}
                </td>

            </tr>
            """
        )

    if sum(valid_scores.values()) == 0:

        distribution_notice = """
        <p>No eligible similarity scores for this run.</p>
        """

    else:

        distribution_notice = ""

    extra_section = f"""

    <section class="panel">

        <h2>Similarity Distribution</h2>

        {distribution_notice}

        <table>

            <thead>

                <tr>

                    <th>Score range</th>

                    <th>Genuine</th>

                    <th>Impostor</th>

                </tr>

            </thead>

            <tbody>

                {"".join(distribution_rows)}

                <tr>

                    <th>Valid scores</th>

                    <td>{valid_scores["genuine"]}</td>

                    <td>{valid_scores["impostor"]}</td>

                </tr>

                <tr>

                    <th>No eligible score</th>

                    <td>{missing_scores["genuine"]}</td>

                    <td>{missing_scores["impostor"]}</td>

                </tr>

                <tr>

                    <th>Excluded predictions</th>

                    <td>{excluded["genuine"]}</td>

                    <td>{excluded["impostor"]}</td>

                </tr>

            </tbody>

        </table>

        <p class="note">

            Scores are uncalibrated model estimates,
            not probabilities.

        </p>

        <p class="note">

            Scores may be generated by a separate analysis
            and do not modify verification results.

        </p>

    </section>

    <section class="panel">

        <h2>Pair Similarity Scores</h2>

        <table>

            <thead>

                <tr>

                    <th>Pair ID</th>

                    <th>Pair Type</th>

                    <th>Similarity Score (0-100)</th>

                </tr>

            </thead>

            <tbody>

                {"".join(score_rows)}

            </tbody>

        </table>

        <p class="note">

            AI explanations are available
            in the local Excel report.

        </p>

    </section>

    """

    content = content.replace(
        "Zero-Shot Experiment Report",
        "Experiment Report"
    )

    if "</main>" in content:

        content = content.replace(
            "</main>",
            extra_section + "\n</main>",
            1
        )

    elif "</body>" in content:

        content = content.replace(
            "</body>",
            extra_section + "\n</body>",
            1
        )

    else:

        content += extra_section

    html_path.write_text(
        content,
        encoding="utf-8"
    )


# =========================================================
# GENERATE EXTENDED REPORTS
# =========================================================

def generate_extended_reports(run_folder):

    run_folder = Path(run_folder)

    rows = read_prediction_rows(
        run_folder
    )

    analysis = collect_analysis(
        rows
    )

    # Raporlar once gecici klasorde olusturulur.
    with TemporaryDirectory(

        prefix="lvlm_reports_"

    ) as temporary_folder:

        temporary_folder = Path(
            temporary_folder
        )

        for file_name in REPORT_INPUT_FILES:

            shutil.copy2(

                run_folder / file_name,

                temporary_folder / file_name
            )

        # Mevcut Excel rapor ureticisi.
        excel_path = export_excel(
            temporary_folder
        )

        # Mevcut HTML rapor ureticisi.
        html_result = generate_report(
            temporary_folder
        )

        if isinstance(html_result, tuple):

            html_path = html_result[0]

        else:

            html_path = html_result

        enhance_excel(
            excel_path,
            analysis
        )

        enhance_html(
            html_path,
            analysis
        )

        final_excel = run_folder / EXCEL_NAME

        final_html = run_folder / HTML_NAME

        shutil.copy2(
            excel_path,
            final_excel
        )

        shutil.copy2(
            html_path,
            final_html
        )

    print("Extended reports generated successfully")

    print("Excel:", final_excel)

    print("HTML:", final_html)

    return final_excel, final_html
