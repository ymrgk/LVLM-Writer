"""LVLM-Writer - Excel Manager

Combines saved zero-shot experiment CSV files into one Excel workbook.
Does not run Qwen or modify the original Database files.
Uses only Python's standard library.

Run latest experiment: python excel_reports/excel_manager.py
Run selected experiment: python excel_reports/excel_manager.py --run outputs/experiments/RUN_FOLDER
"""

from pathlib import Path  # proje ve deney klasorlerinin yollarini bulmak icin
import argparse  # terminalden deney klasorunu secmek icin
import csv  # onceki asamalarda olusturulan CSV dosyalarini okumak icin
from zipfile import ZipFile, ZIP_DEFLATED  # Excel dosyasinin icindeki XML dosyalarini saklamak icin
from xml.etree import ElementTree as ET  # Excel sayfalarinin verilerini olusturmak icin


# mevcut deney klasorunden okuyacagimiz CSV dosyalari ve Excel sayfalari
REPORT_FILES = [
    ("Predictions", "predictions.csv"),
    ("Run Summary", "summary.csv"),
    ("Metrics", "metrics.csv"),
    ("Confusion Matrix", "confusion_matrix.csv"),
    ("Verification Issues", "verification_issues.csv"),
]

# her CSV dosyasinda bulunmasi gereken temel sutunlar
REQUIRED_COLUMNS = {
    "predictions.csv": {"run_id", "pair_id", "pair_type", "ground_truth", "prediction", "result"},
    "summary.csv": {"metric", "value"},
    "metrics.csv": {"metric", "value"},
    "confusion_matrix.csv": {"actual", "predicted_same", "predicted_different"},
    "verification_issues.csv": {"pair_id", "issue", "details"},
}

# orani gosteren metrikleri Excel dosyasinda yuzde olarak bicimlendiriyoruz
PERCENT_METRICS = {"accuracy", "far", "frr", "coverage", "parsed_accuracy_pilot_only"}

# tam sayi olarak kaydedilen metriklerin isimleri
COUNT_METRICS = {
    "random_seed", "selected_pairs", "completed_pairs", "genuine_pairs", "impostor_pairs",
    "correct_predictions", "incorrect_predictions", "unparsed_predictions", "errors",
    "total_pairs", "evaluated_pairs", "unparsed_pairs", "error_pairs", "invalid_rows",
    "genuine_evaluated", "impostor_evaluated", "true_positive", "true_negative",
    "false_positive", "false_negative",
}

# Excel dosyasinin XML yapisini olusturmak icin kullanilan adresler
MAIN_XML = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_XML = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_XML = "http://schemas.openxmlformats.org/package/2006/relationships"
CONTENT_XML = "http://schemas.openxmlformats.org/package/2006/content-types"

ET.register_namespace("", MAIN_XML)
ET.register_namespace("r", REL_XML)


# uzun bir Excel sutun numarasini A, B, C veya AA gibi harflere cevirir
def column_letter(number):
    result = ""
    while number > 0:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result
    return result


# CSV dosyasini okur ve gerekli basliklari kontrol eder
def read_csv(file_path):
    if not file_path.is_file():
        raise FileNotFoundError("Required CSV file not found: " + str(file_path))

    with file_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []  # dosyadaki sutun isimleri
        missing = REQUIRED_COLUMNS[file_path.name] - set(columns)
        if missing:
            raise ValueError(
                f"Missing columns in {file_path.name}: {', '.join(sorted(missing))}"
            )
        rows = list(reader)  # her satirin sutun isimleriyle birlikte tutuldugu liste

    return columns, rows


# secilen deney klasorunu bulur veya son deneyi otomatik secer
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
        # deney klasorleri tarih ve saat bilgisine gore adlandirildigi icin siraliyoruz
        runs = sorted(
            folder for folder in experiments_folder.iterdir()
            if folder.is_dir() and (folder / "predictions.csv").is_file()
        )
        if not runs:
            raise FileNotFoundError("No experiment predictions found")
        run_folder = runs[-1].resolve()

    if not run_folder.is_dir():
        raise FileNotFoundError("Experiment folder not found: " + str(run_folder))
    if not run_folder.is_relative_to(experiments_folder):
        raise ValueError("Run folder must be inside outputs/experiments")

    return run_folder


# CSV icindeki sayisal degerleri Excel icin sayi formatina cevirir
def convert_value(file_name, column, row):
    value = row.get(column, "")
    value = "" if value is None else value.strip()
    if not value:
        # sayisal skor olmadan EER hesaplanmadigi icin bos degeri 0 yapmiyoruz
        if column == "value" and row.get("metric") == "eer":
            return "Not calculated"
        return ""

    if file_name in ("summary.csv", "metrics.csv") and column == "value":
        metric_name = row.get("metric", "")
        if metric_name in PERCENT_METRICS:
            return float(value)
        if metric_name in COUNT_METRICS:
            return int(value)

    if file_name == "predictions.csv":
        if column in ("ground_truth", "prediction"):
            return int(value)
        if column == "duration_seconds":
            return float(value)

    if file_name == "confusion_matrix.csv" and column in ("predicted_same", "predicted_different"):
        return int(value)

    # model cevaplari, ID degerleri ve dosya yollarini metin olarak korur
    return value


# Excel dosyasinin ilk sayfasinda deney ozetini hazirlar
def create_overview(data):
    summary_rows = data["summary.csv"][1]
    metric_rows = data["metrics.csv"][1]
    summary = {row["metric"]: row["value"] for row in summary_rows}
    metrics = {row["metric"]: row["value"] for row in metric_rows}

    # buradaki metrikler dogrudan verification asamasinin CSV dosyasindan gelir
    rows = [
        ["LVLM-WRITER | ZERO-SHOT EXPERIMENT", ""],
        ["Metric", "Value"],
        ["Run ID", summary.get("run_id", "")],
        ["Model", summary.get("model_id", "")],
        ["Prompt", summary.get("prompt_name", "")],
        ["Prompt Version", summary.get("prompt_version", "")],
        ["Total Pairs", int(metrics.get("total_pairs", 0))],
        ["Evaluated Pairs", int(metrics.get("evaluated_pairs", 0))],
        ["Accuracy", float(metrics["accuracy"]) if metrics.get("accuracy") else "N/A"],
        ["FAR", float(metrics["far"]) if metrics.get("far") else "N/A"],
        ["FRR", float(metrics["frr"]) if metrics.get("frr") else "N/A"],
        ["Coverage", float(metrics["coverage"]) if metrics.get("coverage") else "N/A"],
        ["EER", "Not calculated (no threshold scores)"],
        ["Verification Issues", len(data["verification_issues.csv"][1])],
        ["Note", "A small development test does not establish model performance"],
    ]

    # 9 ve 12 arasindaki satirlardaki oranlar yuzde olarak gosterilir
    percent_rows = {9, 10, 11, 12}
    return rows, percent_rows


# tek bir hucreyi sayi veya metin olarak Excel sayfasina ekler
def add_cell(row_xml, row_number, column_number, value, style=0):
    address = column_letter(column_number) + str(row_number)
    attributes = {"r": address}
    if style:
        attributes["s"] = str(style)

    cell = ET.SubElement(row_xml, f"{{{MAIN_XML}}}c", attributes)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        ET.SubElement(cell, f"{{{MAIN_XML}}}v").text = str(value)
    else:
        # metin degeri formule donusmeden Excel hucresine yazilir
        cell.set("t", "inlineStr")
        inline = ET.SubElement(cell, f"{{{MAIN_XML}}}is")
        ET.SubElement(inline, f"{{{MAIN_XML}}}t").text = str(value)


# satirlari basliklari ve yuzde formatlarini koruyarak Excel sayfasina cevirir
def create_sheet_xml(columns, rows, percent_rows=None, overview=False):
    percent_rows = percent_rows or set()
    worksheet = ET.Element(f"{{{MAIN_XML}}}worksheet")

    # Excel dosyasinin baslik satirlarini kaydirma sirasinda sabit tutar
    views = ET.SubElement(worksheet, f"{{{MAIN_XML}}}sheetViews")
    view = ET.SubElement(views, f"{{{MAIN_XML}}}sheetView", {"workbookViewId": "0"})
    freeze_row = 2 if overview else 1
    ET.SubElement(view, f"{{{MAIN_XML}}}pane", {
        "ySplit": str(freeze_row),
        "topLeftCell": "A" + str(freeze_row + 1),
        "activePane": "bottomLeft",
        "state": "frozen",
    })

    # cok uzun dosya yollari Excel tablosunun genisligini gereksiz artirmasin
    widths = ET.SubElement(worksheet, f"{{{MAIN_XML}}}cols")
    for index, column in enumerate(columns, start=1):
        width = 36 if column in ("image_1_path", "image_2_path", "raw_response", "details", "error") else 21
        if overview:
            width = 30 if index == 1 else 55
        ET.SubElement(widths, f"{{{MAIN_XML}}}col", {
            "min": str(index), "max": str(index), "width": str(width), "customWidth": "1"
        })

    sheet_data = ET.SubElement(worksheet, f"{{{MAIN_XML}}}sheetData")
    for row_index, row_values in enumerate(rows, start=1):
        row_xml = ET.SubElement(sheet_data, f"{{{MAIN_XML}}}row", {"r": str(row_index)})
        for col_index, value in enumerate(row_values, start=1):
            style = 0
            if row_index == 1:
                style = 3 if overview else 1
            elif overview and row_index == 2:
                style = 1
            elif col_index == 2 and row_index in percent_rows:
                style = 2
            add_cell(row_xml, row_index, col_index, value, style)

    if overview:
        merges = ET.SubElement(worksheet, f"{{{MAIN_XML}}}mergeCells", {"count": "1"})
        ET.SubElement(merges, f"{{{MAIN_XML}}}mergeCell", {"ref": "A1:B1"})
    elif len(rows) > 1:
        last_column = column_letter(len(columns))
        ET.SubElement(worksheet, f"{{{MAIN_XML}}}autoFilter", {
            "ref": f"A1:{last_column}{len(rows)}"
        })

    return ET.tostring(worksheet, encoding="utf-8", xml_declaration=True)


# Excel dosyasinin baslik ve yuzde bicimlerini tanimlar
def create_styles_xml():
    styles = ET.Element(f"{{{MAIN_XML}}}styleSheet")

    fonts = ET.SubElement(styles, f"{{{MAIN_XML}}}fonts", {"count": "3"})
    normal = ET.SubElement(fonts, f"{{{MAIN_XML}}}font")
    ET.SubElement(normal, f"{{{MAIN_XML}}}sz", {"val": "11"})
    bold = ET.SubElement(fonts, f"{{{MAIN_XML}}}font")
    ET.SubElement(bold, f"{{{MAIN_XML}}}b")
    ET.SubElement(bold, f"{{{MAIN_XML}}}color", {"rgb": "FFFFFFFF"})
    ET.SubElement(bold, f"{{{MAIN_XML}}}sz", {"val": "11"})
    big = ET.SubElement(fonts, f"{{{MAIN_XML}}}font")
    ET.SubElement(big, f"{{{MAIN_XML}}}b")
    ET.SubElement(big, f"{{{MAIN_XML}}}color", {"rgb": "FFFFFFFF"})
    ET.SubElement(big, f"{{{MAIN_XML}}}sz", {"val": "14"})

    fills = ET.SubElement(styles, f"{{{MAIN_XML}}}fills", {"count": "3"})
    ET.SubElement(ET.SubElement(fills, f"{{{MAIN_XML}}}fill"), f"{{{MAIN_XML}}}patternFill", {"patternType": "none"})
    ET.SubElement(ET.SubElement(fills, f"{{{MAIN_XML}}}fill"), f"{{{MAIN_XML}}}patternFill", {"patternType": "gray125"})
    dark = ET.SubElement(ET.SubElement(fills, f"{{{MAIN_XML}}}fill"), f"{{{MAIN_XML}}}patternFill", {"patternType": "solid"})
    ET.SubElement(dark, f"{{{MAIN_XML}}}fgColor", {"rgb": "FF203A5A"})
    ET.SubElement(dark, f"{{{MAIN_XML}}}bgColor", {"indexed": "64"})

    borders = ET.SubElement(styles, f"{{{MAIN_XML}}}borders", {"count": "1"})
    ET.SubElement(borders, f"{{{MAIN_XML}}}border")

    basic = ET.SubElement(styles, f"{{{MAIN_XML}}}cellStyleXfs", {"count": "1"})
    ET.SubElement(basic, f"{{{MAIN_XML}}}xf", {"numFmtId": "0", "fontId": "0", "fillId": "0", "borderId": "0"})

    cell_formats = ET.SubElement(styles, f"{{{MAIN_XML}}}cellXfs", {"count": "4"})
    for number_format, font, fill in [(0, 0, 0), (0, 1, 2), (10, 0, 0), (0, 2, 2)]:
        ET.SubElement(cell_formats, f"{{{MAIN_XML}}}xf", {
            "numFmtId": str(number_format), "fontId": str(font),
            "fillId": str(fill), "borderId": "0", "xfId": "0",
            "applyFont": "1", "applyFill": "1", "applyNumberFormat": "1",
        })

    normal_style = ET.SubElement(styles, f"{{{MAIN_XML}}}cellStyles", {"count": "1"})
    ET.SubElement(normal_style, f"{{{MAIN_XML}}}cellStyle", {"name": "Normal", "xfId": "0"})
    return ET.tostring(styles, encoding="utf-8", xml_declaration=True)


# Excel dosyasinda hangi sayfalarin bulunacagini kaydeder
def create_workbook_xml(sheet_names):
    workbook = ET.Element(f"{{{MAIN_XML}}}workbook")
    sheets = ET.SubElement(workbook, f"{{{MAIN_XML}}}sheets")
    for index, name in enumerate(sheet_names, start=1):
        ET.SubElement(sheets, f"{{{MAIN_XML}}}sheet", {
            "name": name, "sheetId": str(index), f"{{{REL_XML}}}id": f"rId{index}",
        })
    return ET.tostring(workbook, encoding="utf-8", xml_declaration=True)


# Excel dosyasindaki sayfa baglantilarini olusturur
def create_workbook_relationships(sheet_count):
    relationships = ET.Element(f"{{{PACKAGE_REL_XML}}}Relationships")
    for index in range(1, sheet_count + 1):
        ET.SubElement(relationships, f"{{{PACKAGE_REL_XML}}}Relationship", {
            "Id": f"rId{index}",
            "Type": REL_XML + "/worksheet",
            "Target": f"worksheets/sheet{index}.xml",
        })
    ET.SubElement(relationships, f"{{{PACKAGE_REL_XML}}}Relationship", {
        "Id": f"rId{sheet_count + 1}",
        "Type": REL_XML + "/styles", "Target": "styles.xml",
    })
    return ET.tostring(relationships, encoding="utf-8", xml_declaration=True)


# Excel dosyasinin XML dosyalarini tanimlayan bilgileri olusturur
def create_content_types(sheet_count):
    content = ET.Element(f"{{{CONTENT_XML}}}Types")
    ET.SubElement(content, f"{{{CONTENT_XML}}}Default", {
        "Extension": "rels",
        "ContentType": "application/vnd.openxmlformats-package.relationships+xml",
    })
    ET.SubElement(content, f"{{{CONTENT_XML}}}Default", {
        "Extension": "xml", "ContentType": "application/xml",
    })
    types = [("/xl/workbook.xml", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"),
             ("/xl/styles.xml", "application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml")]
    types.extend((f"/xl/worksheets/sheet{i}.xml", "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml") for i in range(1, sheet_count + 1))
    for part, content_type in types:
        ET.SubElement(content, f"{{{CONTENT_XML}}}Override", {
            "PartName": part, "ContentType": content_type,
        })
    return ET.tostring(content, encoding="utf-8", xml_declaration=True)


# Excel dosyasinin ana workbook bilgisine ulasmasini saglar
def create_root_relationships():
    relationships = ET.Element(f"{{{PACKAGE_REL_XML}}}Relationships")
    ET.SubElement(relationships, f"{{{PACKAGE_REL_XML}}}Relationship", {
        "Id": "rId1", "Type": REL_XML + "/officeDocument", "Target": "xl/workbook.xml",
    })
    return ET.tostring(relationships, encoding="utf-8", xml_declaration=True)


# paket XML dosyalarinda standart isim alanini korur
def package_xml(content):
    content = content.replace(b"<ns0:", b"<").replace(b"</ns0:", b"</")
    return content.replace(b"xmlns:ns0=", b"xmlns=")


# secilen deneyin CSV sonuclarindan tek bir Excel raporu olusturur
def export_excel(run_folder):
    data = {}  # dosya isimlerine gore CSV basliklari ve satirlari
    for sheet_name, file_name in REPORT_FILES:
        data[file_name] = read_csv(run_folder / file_name)

    overview_rows, overview_percent_rows = create_overview(data)
    sheet_names = ["Overview"] + [sheet_name for sheet_name, file_name in REPORT_FILES]
    sheet_files = [
        create_sheet_xml(["Metric", "Value"], overview_rows, overview_percent_rows, overview=True)
    ]

    # her CSV dosyasini sutunlarini koruyarak ayri Excel sayfasina ekler
    for sheet_name, file_name in REPORT_FILES:
        columns, rows = data[file_name]
        excel_rows = [columns]
        percent_rows = set()
        for index, row in enumerate(rows, start=2):
            excel_rows.append([convert_value(file_name, column, row) for column in columns])
            if file_name in ("summary.csv", "metrics.csv") and row.get("metric") in PERCENT_METRICS:
                percent_rows.add(index)
        sheet_files.append(create_sheet_xml(columns, excel_rows, percent_rows))
        print(f"Added sheet: {sheet_name} ({len(rows)} rows)")

    report_file = run_folder / "LVLM_Writer_Zero_Shot_Report.xlsx"
    with ZipFile(report_file, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", package_xml(create_content_types(len(sheet_names))))
        archive.writestr("_rels/.rels", package_xml(create_root_relationships()))
        archive.writestr("xl/workbook.xml", create_workbook_xml(sheet_names))
        archive.writestr("xl/_rels/workbook.xml.rels", package_xml(create_workbook_relationships(len(sheet_names))))
        archive.writestr("xl/styles.xml", create_styles_xml())
        for index, content in enumerate(sheet_files, start=1):
            archive.writestr(f"xl/worksheets/sheet{index}.xml", content)

    return report_file


# terminalden deney klasorunu alir ve Excel raporunu hazirlar
def main():
    parser = argparse.ArgumentParser(description="LVLM-Writer Excel Manager")
    parser.add_argument("--run", help="Experiment folder relative to project or absolute path")
    args = parser.parse_args()

    project_folder = Path(__file__).resolve().parent.parent
    try:
        run_folder = find_run_folder(project_folder, args.run)
        report_file = export_excel(run_folder)
    except (FileNotFoundError, ValueError, KeyError, OSError) as error:
        raise SystemExit(f"ERROR: {error}") from error

    print("\nEXCEL REPORT COMPLETED")
    print("Experiment folder:", run_folder)
    print("Excel report:", report_file)
    print("Original Database files were not modified")


if __name__ == "__main__":
    main()
