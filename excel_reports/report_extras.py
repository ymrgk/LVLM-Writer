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
            temporary_folder, analysis=analysis
        )

        # Mevcut HTML rapor ureticisi.
        html_result = generate_report(
            temporary_folder
        )

        if isinstance(html_result, tuple):

            html_path = html_result[0]

        else:

            html_path = html_result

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
