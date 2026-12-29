"""LVLM-Writer - Simple Excel Report

Creates a six-sheet academic Excel report from saved experiment CSV files.
Only report presentation changes. The model, dataset and metrics are not modified.
No external Excel library is needed.

Usage: python excel_reports/excel_manager.py --run outputs/experiments/RUN_ID
"""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as ET
import argparse
import csv
import re
import sys

# Input CSV files are unchanged and remain the full technical record.
REPORT_FILES = [
    'predictions.csv', 'summary.csv', 'metrics.csv',
    'confusion_matrix.csv', 'verification_issues.csv',
]
REQUIRED_COLUMNS = {
    'predictions.csv': {'pair_id', 'pair_type', 'ground_truth', 'prediction', 'result'},
    'summary.csv': {'metric', 'value'},
    'metrics.csv': {'metric', 'value'},
    'confusion_matrix.csv': {'actual', 'predicted_same', 'predicted_different'},
    'verification_issues.csv': {'pair_id', 'issue', 'details'},
}
PERCENT_METRICS = {'accuracy', 'far', 'frr', 'coverage', 'parsed_accuracy_pilot_only'}
COUNT_METRICS = {
    'random_seed', 'selected_pairs', 'completed_pairs', 'genuine_pairs', 'impostor_pairs',
    'correct_predictions', 'incorrect_predictions', 'unparsed_predictions', 'errors',
    'total_pairs', 'evaluated_pairs', 'unparsed_pairs', 'error_pairs', 'invalid_rows',
    'genuine_evaluated', 'impostor_evaluated', 'true_positive', 'true_negative',
    'false_positive', 'false_negative',
}
SCORE_RANGES = [('0-20', 0, 20), ('21-40', 21, 40), ('41-60', 41, 60),
                ('61-80', 61, 80), ('81-100', 81, 100)]
SHEET_NAMES = ['Overview', 'Predictions', 'Metrics', 'Confusion Matrix',
               'Verification Issues', 'Similarity Distribution']

MAIN = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
DOC_REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PKG_REL = 'http://schemas.openxmlformats.org/package/2006/relationships'
CONTENT = 'http://schemas.openxmlformats.org/package/2006/content-types'
CHART = 'http://schemas.openxmlformats.org/drawingml/2006/chart'
DRAW = 'http://schemas.openxmlformats.org/drawingml/2006/main'
SHEET_DRAW = 'http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing'
ET.register_namespace('', MAIN)
ET.register_namespace('r', DOC_REL)
ET.register_namespace('c', CHART)
ET.register_namespace('a', DRAW)
ET.register_namespace('xdr', SHEET_DRAW)


def tag(namespace, name):
    return '{' + namespace + '}' + name


def xml_bytes(node):
    content = ET.tostring(node, encoding='utf-8', xml_declaration=True)
    # Packaging relationships use the unprefixed default namespace for Excel compatibility.
    if node.tag.startswith('{' + PKG_REL + '}') or node.tag.startswith('{' + CONTENT + '}'):
        content = (content.replace(b'<ns0:', b'<')
                          .replace(b'</ns0:', b'</')
                          .replace(b'xmlns:ns0=', b'xmlns='))
    return content


def column_letter(index):
    result = ''
    while index:
        index, remainder = divmod(index-1, 26)
        result = chr(65+remainder) + result
    return result


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError('Required CSV file not found: ' + str(path))
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_COLUMNS[path.name] - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing columns in {path.name}: {", ".join(sorted(missing))}')
        return list(reader)


def find_run_folder(project_folder, selected_run):
    experiments = (project_folder / 'outputs' / 'experiments').resolve()
    if not experiments.is_dir():
        raise FileNotFoundError('Experiment results folder not found')
    if selected_run:
        path = Path(selected_run).expanduser()
        run = (path if path.is_absolute() else project_folder / path).resolve()
    else:
        runs = sorted(p for p in experiments.iterdir()
                      if p.is_dir() and (p / 'predictions.csv').is_file())
        if not runs:
            raise FileNotFoundError('No experiment predictions found')
        run = runs[-1].resolve()
    if not run.is_dir() or not run.is_relative_to(experiments):
        raise ValueError('Run folder must be inside outputs/experiments')
    return run


def metric_value(metric, value):
    if value in ('', None):
        return 'Not calculated' if metric == 'eer' else 'N/A'
    if metric in PERCENT_METRICS:
        return float(value)
    if metric in COUNT_METRICS:
        return int(value)
    return value


def pair_type_label(value):
    return {'genuine': 'Same Writer', 'impostor': 'Different Writer'}.get(
        str(value).strip().lower(), value)


def decision_label(value):
    return {'1': 'SAME', '0': 'DIFFERENT'}.get(str(value).strip(), '')


def clean_text(value):
    # Protect Excel cells from invalid XML characters. All text is written as text.
    return re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F]', '', str(value or ''))[:32767]


def overview_rows(summary, metrics, issue_count):
    # Run Summary is consolidated here; metrics are repeated briefly for quick reading.
    items = [
        ('Run ID', summary.get('run_id', '')),
        ('Model', summary.get('model_id', '')),
        ('Prompt', summary.get('prompt_name', '')),
        ('Prompt Version', summary.get('prompt_version', '')),
        ('Prompt ID', summary.get('prompt_id', 'Not recorded (legacy run)')),
        ('Prompt Technique', summary.get('prompt_technique', '')),
        ('Prompt SHA-256', summary.get('prompt_sha256', '')),
        ('Input Format', summary.get('input_format', 'Not recorded (legacy run)')),
        ('Pair Set', summary.get('pair_set', '')),
        ('Pair Set ID', summary.get('pair_set_id', '')),
        ('Random Seed', metric_value('random_seed', summary.get('random_seed'))),
        ('Selected Pairs', metric_value('selected_pairs', summary.get('selected_pairs'))),
        ('Completed Pairs', metric_value('completed_pairs', summary.get('completed_pairs'))),
        ('Same Writer Pairs', metric_value('genuine_pairs', summary.get('genuine_pairs'))),
        ('Different Writer Pairs', metric_value('impostor_pairs', summary.get('impostor_pairs'))),
        ('Total Pairs', metric_value('total_pairs', metrics.get('total_pairs'))),
        ('Evaluated Pairs', metric_value('evaluated_pairs', metrics.get('evaluated_pairs'))),
        ('Accuracy', metric_value('accuracy', metrics.get('accuracy'))),
        ('FAR', metric_value('far', metrics.get('far'))),
        ('FRR', metric_value('frr', metrics.get('frr'))),
        ('EER', metric_value('eer', metrics.get('eer'))),
        ('Coverage', metric_value('coverage', metrics.get('coverage'))),
        ('Verification Issues', issue_count),
        ('Score Note', 'Scores are uncalibrated estimates, not verified threshold scores.'),
    ]
    return [['Item', 'Value']] + [[label, value] for label, value in items]


def prediction_rows(predictions, analysis):
    columns = ['Pair ID', 'Prompt ID', 'Pair Type', 'Writer 1', 'Writer 2', 'Actual Label',
               'Model Prediction', 'Result', 'Similarity Score (0-100)',
               'AI Explanation', 'Inference Time (s)', 'Analysis Decision',
               'Analysis Status', 'Analysis Time (s)', 'Error']
    result = [columns]
    if len(predictions) != len(analysis):
        raise ValueError('Prediction and analysis row counts do not match')
    for row, item in zip(predictions, analysis):
        if row.get('pair_id') != item.get('pair_id'):
            raise ValueError('Prediction/analysis Pair ID mismatch')
        status = row.get('analysis_status', '')
        error = row.get('error', '')
        if not error and row.get('analysis_error'):
            error = 'Analysis: ' + row['analysis_error']
        def seconds(value):
            try:
                return round(float(value), 3) if str(value).strip() else ''
            except (TypeError, ValueError):
                return str(value or '')
        result.append([
            row.get('pair_id', ''), row.get('prompt_id', ''),
            pair_type_label(row.get('pair_type', '')),
            row.get('writer_1_id', ''), row.get('writer_2_id', ''),
            decision_label(row.get('ground_truth')), decision_label(row.get('prediction')),
            (row.get('result', '') or '').capitalize(),
            item.get('similarity_score') if item.get('similarity_score') is not None else '',
            item.get('explanation', ''), seconds(row.get('duration_seconds')),
            decision_label(row.get('analysis_prediction')),
            status, seconds(row.get('analysis_duration_seconds')), error,
        ])
    return result


def metric_rows(metrics):
    keys = [
        ('total_pairs', 'Total Pairs'), ('evaluated_pairs', 'Evaluated Pairs'),
        ('unparsed_pairs', 'Unparsed Pairs'), ('error_pairs', 'Error Pairs'),
        ('invalid_rows', 'Invalid Rows'), ('genuine_evaluated', 'Same Writer Evaluated'),
        ('impostor_evaluated', 'Different Writer Evaluated'),
        ('true_positive', 'TP'), ('true_negative', 'TN'),
        ('false_positive', 'FP'), ('false_negative', 'FN'),
        ('accuracy', 'Accuracy'), ('far', 'FAR'), ('frr', 'FRR'),
        ('eer', 'EER'), ('coverage', 'Coverage'),
    ]
    rows = [['Metric', 'Value']]
    for name, label in keys:
        rows.append([label, metric_value(name, metrics.get(name))])
    return rows


def confusion_rows(rows):
    result = [['Actual Class', 'Predicted SAME', 'Predicted DIFFERENT']]
    for item in rows:
        result.append([pair_type_label(item.get('actual', '')),
                       int(item.get('predicted_same') or 0),
                       int(item.get('predicted_different') or 0)])
    return result


def issue_rows(issues):
    return [['Pair ID', 'Issue', 'Details']] + [
        [r.get('pair_id', ''), r.get('issue', ''), r.get('details', '')]
        for r in issues]


def distribution_rows(analysis):
    counts = {name: {'genuine': 0, 'impostor': 0} for name, _, _ in SCORE_RANGES}
    valid = {'genuine': 0, 'impostor': 0}
    missing = {'genuine': 0, 'impostor': 0}
    excluded = {'genuine': 0, 'impostor': 0}
    for item in analysis:
        group = item.get('pair_type')
        if group not in ('genuine', 'impostor'):
            continue
        if not item.get('eligible'):
            excluded[group] += 1
            continue
        score = item.get('similarity_score')
        if score is None:
            missing[group] += 1
            continue
        valid[group] += 1
        for name, lower, upper in SCORE_RANGES:
            if lower <= score <= upper:
                counts[name][group] += 1
                break
    rows = [['Score Range', 'Same Writer Pairs', 'Different Writer Pairs']]
    rows += [[label, counts[label]['genuine'], counts[label]['impostor']]
             for label, _, _ in SCORE_RANGES]
    rows += [
        ['Valid Scores', valid['genuine'], valid['impostor']],
        ['No Eligible Score', missing['genuine'], missing['impostor']],
        ['Excluded Predictions', excluded['genuine'], excluded['impostor']],
    ]
    return rows, sum(valid.values())


def make_styles_xml():
    root = ET.Element(tag(MAIN, 'styleSheet'))
    formats = ET.SubElement(root, tag(MAIN, 'numFmts'), {'count': '1'})
    ET.SubElement(formats, tag(MAIN, 'numFmt'), {
        'numFmtId': '164', 'formatCode': '0.00%'})
    fonts = ET.SubElement(root, tag(MAIN, 'fonts'), {'count': '2'})
    for bold in (False, True):
        f = ET.SubElement(fonts, tag(MAIN, 'font'))
        ET.SubElement(f, tag(MAIN, 'sz'), {'val': '11'})
        ET.SubElement(f, tag(MAIN, 'name'), {'val': 'Arial'})
        ET.SubElement(f, tag(MAIN, 'color'), {'rgb': 'FF222222'})
        if bold:
            ET.SubElement(f, tag(MAIN, 'b'))
    fills = ET.SubElement(root, tag(MAIN, 'fills'), {'count': '3'})
    for kind in ('none', 'gray125'):
        ET.SubElement(ET.SubElement(fills, tag(MAIN, 'fill')),
                      tag(MAIN, 'patternFill'), {'patternType': kind})
    pf = ET.SubElement(ET.SubElement(fills, tag(MAIN, 'fill')),
                       tag(MAIN, 'patternFill'), {'patternType': 'solid'})
    ET.SubElement(pf, tag(MAIN, 'fgColor'), {'rgb': 'FFDCE5ED'})
    ET.SubElement(pf, tag(MAIN, 'bgColor'), {'indexed': '64'})
    borders = ET.SubElement(root, tag(MAIN, 'borders'), {'count': '2'})
    ET.SubElement(borders, tag(MAIN, 'border'))
    thin = ET.SubElement(borders, tag(MAIN, 'border'))
    for edge in ('left', 'right', 'top', 'bottom'):
        e = ET.SubElement(thin, tag(MAIN, edge), {'style': 'thin'})
        ET.SubElement(e, tag(MAIN, 'color'), {'rgb': 'FFD3D3D3'})
    ET.SubElement(thin, tag(MAIN, 'diagonal'))
    xfs = ET.SubElement(root, tag(MAIN, 'cellStyleXfs'), {'count': '1'})
    ET.SubElement(xfs, tag(MAIN, 'xf'), {'numFmtId': '0', 'fontId': '0',
                                      'fillId': '0', 'borderId': '0'})
    # 0 normal, 1 header, 2 percentage, 3 seconds, 4 wrapped text.
    cxf = ET.SubElement(root, tag(MAIN, 'cellXfs'), {'count': '5'})
    for i, (num, font, fill, wrapped) in enumerate([
        (0, 0, 0, False), (0, 1, 2, True), (164, 0, 0, False),
        (2, 0, 0, False), (0, 0, 0, True)
    ]):
        xf = ET.SubElement(cxf, tag(MAIN, 'xf'), {
            'numFmtId': str(num), 'fontId': str(font), 'fillId': str(fill),
            'borderId': '1', 'xfId': '0', 'applyAlignment': '1',
            'applyFont': '1', 'applyFill': '1', 'applyBorder': '1',
            'applyNumberFormat': '1',
        })
        ET.SubElement(xf, tag(MAIN, 'alignment'), {
            'vertical': 'center', 'wrapText': '1' if wrapped else '0'
        })
    styles = ET.SubElement(root, tag(MAIN, 'cellStyles'), {'count': '1'})
    ET.SubElement(styles, tag(MAIN, 'cellStyle'), {'name': 'Normal', 'xfId': '0'})
    return xml_bytes(root)


def make_sheet_xml(rows, widths, percent_rows=(), decimal_cols=(),
                   wrap_cols=(), notes=(), with_chart=False, autofilter=True):
    root = ET.Element(tag(MAIN, 'worksheet'))
    views = ET.SubElement(root, tag(MAIN, 'sheetViews'))
    v = ET.SubElement(views, tag(MAIN, 'sheetView'), {'workbookViewId': '0'})
    ET.SubElement(v, tag(MAIN, 'pane'), {'ySplit': '1', 'topLeftCell': 'A2',
                                        'activePane': 'bottomLeft', 'state': 'frozen'})
    columns = ET.SubElement(root, tag(MAIN, 'cols'))
    for i, width in enumerate(widths, 1):
        ET.SubElement(columns, tag(MAIN, 'col'), {
            'min': str(i), 'max': str(i), 'width': str(width), 'customWidth': '1'})
    data = ET.SubElement(root, tag(MAIN, 'sheetData'))
    all_rows = list(rows) + [[text] for text in notes]
    for n, items in enumerate(all_rows, 1):
        height = 28 if n == 1 else 21
        if len(widths) >= 14 and n > 1:
            explanation = str(items[8] if len(items) > 8 else '')
            height = min(165, max(24, ((len(explanation) + 60) // 61) * 18)) if explanation else 22
        if n > len(rows):
            height = 23
        row_el = ET.SubElement(data, tag(MAIN, 'row'), {
            'r': str(n), 'ht': str(height), 'customHeight': '1'})
        for col, value in enumerate(items, 1):
            style = 1 if n == 1 else 0
            if n in percent_rows and col == 2:
                style = 2
            if col in decimal_cols and n > 1:
                style = 3
            if (col in wrap_cols or n > len(rows)) and n > 1:
                style = 4
            cell = ET.SubElement(row_el, tag(MAIN, 'c'), {
                'r': f'{column_letter(col)}{n}', 's': str(style)})
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                ET.SubElement(cell, tag(MAIN, 'v')).text = str(value)
            else:
                cell.set('t', 'inlineStr')
                ET.SubElement(ET.SubElement(cell, tag(MAIN, 'is')),
                              tag(MAIN, 't')).text = clean_text(value)
    if autofilter and len(rows) > 1:
        ET.SubElement(root, tag(MAIN, 'autoFilter'), {
            'ref': f'A1:{column_letter(len(rows[0]))}{len(rows)}'})
    if with_chart:
        ET.SubElement(root, tag(MAIN, 'drawing'), {tag(DOC_REL, 'id'): 'rId1'})
    return xml_bytes(root)


def make_workbook_xml(sheet_names=None):
    if sheet_names is None:
        sheet_names = SHEET_NAMES
    root = ET.Element(tag(MAIN, 'workbook'))
    sheets = ET.SubElement(root, tag(MAIN, 'sheets'))
    for i, name in enumerate(sheet_names, 1):
        ET.SubElement(sheets, tag(MAIN, 'sheet'), {
            'name': name, 'sheetId': str(i), tag(DOC_REL, 'id'): f'rId{i}'})
    return xml_bytes(root)


def make_relationships(entries):
    root = ET.Element(tag(PKG_REL, 'Relationships'))
    for id_, type_, target in entries:
        ET.SubElement(root, tag(PKG_REL, 'Relationship'), {
            'Id': id_, 'Type': DOC_REL + '/' + type_, 'Target': target})
    return xml_bytes(root)


def make_content_types(has_chart, sheet_count=6):
    root = ET.Element(tag(CONTENT, 'Types'))
    for ext, ctype in [('rels', 'application/vnd.openxmlformats-package.relationships+xml'),
                       ('xml', 'application/xml')]:
        ET.SubElement(root, tag(CONTENT, 'Default'), {'Extension': ext, 'ContentType': ctype})
    types = [('/xl/workbook.xml', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml'),
             ('/xl/styles.xml', 'application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml')]
    types += [(f'/xl/worksheets/sheet{i}.xml',
               'application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml')
              for i in range(1, sheet_count + 1)]
    if has_chart:
        types += [('/xl/charts/chart1.xml', 'application/vnd.openxmlformats-officedocument.drawingml.chart+xml'),
                  ('/xl/drawings/drawing1.xml', 'application/vnd.openxmlformats-officedocument.drawing+xml')]
    for path, ctype in types:
        ET.SubElement(root, tag(CONTENT, 'Override'), {
            'PartName': path, 'ContentType': ctype})
    return xml_bytes(root)


def make_chart_title(text):
    node = ET.Element(tag(CHART, 'title'))
    rich = ET.SubElement(ET.SubElement(node, tag(CHART, 'tx')), tag(CHART, 'rich'))
    ET.SubElement(rich, tag(DRAW, 'bodyPr'))
    ET.SubElement(rich, tag(DRAW, 'lstStyle'))
    p = ET.SubElement(rich, tag(DRAW, 'p'))
    r = ET.SubElement(p, tag(DRAW, 'r'))
    ET.SubElement(r, tag(DRAW, 'rPr'), {'lang': 'en-US', 'sz': '1100'})
    ET.SubElement(r, tag(DRAW, 't')).text = text
    return node


def make_chart_xml(dist_rows):
    # One conventional 2D column chart; the CSV-derived counts remain in the table.
    cs = ET.Element(tag(CHART, 'chartSpace'))
    ET.SubElement(cs, tag(CHART, 'lang'), {'val': 'en-US'})
    chart = ET.SubElement(cs, tag(CHART, 'chart'))
    chart.append(make_chart_title('Similarity Score Distribution'))
    plot = ET.SubElement(chart, tag(CHART, 'plotArea'))
    ET.SubElement(plot, tag(CHART, 'layout'))
    bars = ET.SubElement(plot, tag(CHART, 'barChart'))
    ET.SubElement(bars, tag(CHART, 'barDir'), {'val': 'col'})
    ET.SubElement(bars, tag(CHART, 'grouping'), {'val': 'clustered'})
    for ix, (col, label, colour) in enumerate([
        ('B', 'Same Writer Pairs', 'FF8794A0'),
        ('C', 'Different Writer Pairs', 'FFC4CDD5'),
    ]):
        series = ET.SubElement(bars, tag(CHART, 'ser'))
        ET.SubElement(series, tag(CHART, 'idx'), {'val': str(ix)})
        ET.SubElement(series, tag(CHART, 'order'), {'val': str(ix)})
        tx = ET.SubElement(series, tag(CHART, 'tx'))
        ET.SubElement(tx, tag(CHART, 'v')).text = label
        sp = ET.SubElement(series, tag(CHART, 'spPr'))
        ET.SubElement(sp, tag(DRAW, 'solidFill')).append(
            ET.Element(tag(DRAW, 'srgbClr'), {'val': colour[-6:]}))
        cat_ref = ET.SubElement(ET.SubElement(series, tag(CHART, 'cat')),
                                tag(CHART, 'strRef'))
        ET.SubElement(cat_ref, tag(CHART, 'f')).text = "'Similarity Distribution'!$A$2:$A$6"
        cache = ET.SubElement(cat_ref, tag(CHART, 'strCache'))
        ET.SubElement(cache, tag(CHART, 'ptCount'), {'val': '5'})
        for idx, row in enumerate(dist_rows[1:6]):
            pt = ET.SubElement(cache, tag(CHART, 'pt'), {'idx': str(idx)})
            ET.SubElement(pt, tag(CHART, 'v')).text = row[0]
        val_ref = ET.SubElement(ET.SubElement(series, tag(CHART, 'val')),
                                tag(CHART, 'numRef'))
        ET.SubElement(val_ref, tag(CHART, 'f')).text = f"'Similarity Distribution'!${col}$2:${col}$6"
        num_cache = ET.SubElement(val_ref, tag(CHART, 'numCache'))
        ET.SubElement(num_cache, tag(CHART, 'formatCode')).text = '0'
        ET.SubElement(num_cache, tag(CHART, 'ptCount'), {'val': '5'})
        for idx, row in enumerate(dist_rows[1:6]):
            pt = ET.SubElement(num_cache, tag(CHART, 'pt'), {'idx': str(idx)})
            ET.SubElement(pt, tag(CHART, 'v')).text = str(row[ix+1])
    ET.SubElement(bars, tag(CHART, 'gapWidth'), {'val': '110'})
    ET.SubElement(bars, tag(CHART, 'axId'), {'val': '100001'})
    ET.SubElement(bars, tag(CHART, 'axId'), {'val': '100002'})
    cat_ax = ET.SubElement(plot, tag(CHART, 'catAx'))
    ET.SubElement(cat_ax, tag(CHART, 'axId'), {'val': '100001'})
    scaling = ET.SubElement(cat_ax, tag(CHART, 'scaling'))
    ET.SubElement(scaling, tag(CHART, 'orientation'), {'val': 'minMax'})
    ET.SubElement(cat_ax, tag(CHART, 'axPos'), {'val': 'b'})
    cat_ax.append(make_chart_title('Similarity score range (0-100)'))
    ET.SubElement(cat_ax, tag(CHART, 'tickLblPos'), {'val': 'nextTo'})
    ET.SubElement(cat_ax, tag(CHART, 'crossAx'), {'val': '100002'})
    ET.SubElement(cat_ax, tag(CHART, 'crosses'), {'val': 'autoZero'})
    val_ax = ET.SubElement(plot, tag(CHART, 'valAx'))
    ET.SubElement(val_ax, tag(CHART, 'axId'), {'val': '100002'})
    scale = ET.SubElement(val_ax, tag(CHART, 'scaling'))
    ET.SubElement(scale, tag(CHART, 'orientation'), {'val': 'minMax'})
    ET.SubElement(scale, tag(CHART, 'min'), {'val': '0'})
    ET.SubElement(val_ax, tag(CHART, 'axPos'), {'val': 'l'})
    val_ax.append(make_chart_title('Number of pairs'))
    ET.SubElement(val_ax, tag(CHART, 'numFmt'), {'formatCode': '0', 'sourceLinked': '0'})
    ET.SubElement(val_ax, tag(CHART, 'tickLblPos'), {'val': 'nextTo'})
    ET.SubElement(val_ax, tag(CHART, 'crossAx'), {'val': '100001'})
    ET.SubElement(val_ax, tag(CHART, 'crosses'), {'val': 'autoZero'})
    legend = ET.SubElement(chart, tag(CHART, 'legend'))
    ET.SubElement(legend, tag(CHART, 'legendPos'), {'val': 'b'})
    ET.SubElement(legend, tag(CHART, 'layout'))
    ET.SubElement(chart, tag(CHART, 'plotVisOnly'), {'val': '1'})
    return xml_bytes(cs)


def make_drawing_xml():
    root = ET.Element(tag(SHEET_DRAW, 'wsDr'))
    anchor = ET.SubElement(root, tag(SHEET_DRAW, 'twoCellAnchor'))
    first = ET.SubElement(anchor, tag(SHEET_DRAW, 'from'))
    for name, value in [('col', 4), ('colOff', 0), ('row', 1), ('rowOff', 0)]:
        ET.SubElement(first, tag(SHEET_DRAW, name)).text = str(value)
    last = ET.SubElement(anchor, tag(SHEET_DRAW, 'to'))
    for name, value in [('col', 15), ('colOff', 0), ('row', 21), ('rowOff', 0)]:
        ET.SubElement(last, tag(SHEET_DRAW, name)).text = str(value)
    frame = ET.SubElement(anchor, tag(SHEET_DRAW, 'graphicFrame'), {'macro': ''})
    props = ET.SubElement(frame, tag(SHEET_DRAW, 'nvGraphicFramePr'))
    ET.SubElement(props, tag(SHEET_DRAW, 'cNvPr'), {'id': '2', 'name': 'Similarity Distribution Chart'})
    ET.SubElement(props, tag(SHEET_DRAW, 'cNvGraphicFramePr'))
    xform = ET.SubElement(frame, tag(SHEET_DRAW, 'xfrm'))
    ET.SubElement(xform, tag(DRAW, 'off'), {'x': '0', 'y': '0'})
    ET.SubElement(xform, tag(DRAW, 'ext'), {'cx': '0', 'cy': '0'})
    graphic = ET.SubElement(frame, tag(DRAW, 'graphic'))
    graphic_data = ET.SubElement(graphic, tag(DRAW, 'graphicData'), {'uri': CHART})
    ET.SubElement(graphic_data, tag(CHART, 'chart'), {tag(DOC_REL, 'id'): 'rId1'})
    ET.SubElement(anchor, tag(SHEET_DRAW, 'clientData'))
    return xml_bytes(root)



def export_prompt_history_excel(project_folder):
    """Export all recorded experiment-to-prompt links in a simple separate Excel.

    This is not a metric calculator. Only stored data is displayed.
    """
    from prompting.registry import export_prompt_history

    project_folder = Path(project_folder)
    history_path = export_prompt_history(project_folder)
    catalog_path = project_folder / 'outputs' / 'prompt_catalog.csv'
    def read_tracking_file(path):
        with path.open(encoding='utf-8-sig', newline='') as file:
            return list(csv.DictReader(file))

    history = read_tracking_file(history_path)
    catalog = read_tracking_file(catalog_path)

    keys = ['Run ID', 'Model', 'Prompt ID', 'Technique', 'Prompt Name',
            'Prompt Version', 'Pair Set ID', 'Status', 'Evaluated Pairs',
            'Accuracy', 'FAR', 'FRR', 'EER', 'Coverage']
    headings = [
        'Run ID', 'Model', 'Prompt ID', 'Technique', 'Prompt Name',
        'Version', 'Pair Set ID', 'Status', 'Evaluated Pairs',
        'Accuracy (%)', 'FAR (%)', 'FRR (%)', 'EER (%)', 'Coverage (%)'
    ]

    def display_value(key, value):
        if key in ('Accuracy', 'FAR', 'FRR', 'EER', 'Coverage'):
            if not str(value).strip():
                return ''
            try:
                return round(float(value) * 100, 2)
            except ValueError:
                return ''
        if key == 'Evaluated Pairs' and str(value).isdigit():
            return int(value)
        return value

    experiments = [headings]
    for item in history:
        experiments.append([display_value(key, item.get(key, '')) for key in keys])
    catalog_headings = ['Prompt ID', 'Technique', 'Prompt Name', 'Version', 'SHA-256']
    catalog_table = [catalog_headings] + [
        [entry.get(key, '') for key in catalog_headings] for entry in catalog
    ]
    sheets = [
        make_sheet_xml(experiments, [39, 31, 19, 22, 33, 17, 26, 16, 20,
                                     19, 14, 14, 15, 20], autofilter=True),
        make_sheet_xml(catalog_table, [19, 22, 33, 15, 68], autofilter=True),
    ]
    dest = project_folder / 'outputs' / 'Prompt_Experiment_History.xlsx'
    names = ['Experiments', 'Prompt Catalog']
    with ZipFile(dest, 'w', ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', make_content_types(False, len(names)))
        z.writestr('_rels/.rels', make_relationships([
            ('rId1', 'officeDocument', 'xl/workbook.xml')]))
        z.writestr('xl/workbook.xml', make_workbook_xml(names))
        z.writestr('xl/_rels/workbook.xml.rels', make_relationships(
            [(f'rId{i}', 'worksheet', f'worksheets/sheet{i}.xml')
             for i in range(1, len(names)+1)]
            + [(f'rId{len(names)+1}', 'styles', 'styles.xml')] ))
        z.writestr('xl/styles.xml', make_styles_xml())
        for index, content in enumerate(sheets, 1):
            z.writestr(f'xl/worksheets/sheet{index}.xml', content)
    return dest

def export_excel(run_folder, analysis=None):
    """Write the same report directly from saved CSV data; no model inference."""
    run_folder = Path(run_folder)
    data = {filename: read_csv(run_folder / filename) for filename in REPORT_FILES}
    summary = {r['metric']: r['value'] for r in data['summary.csv']}
    metrics = {r['metric']: r['value'] for r in data['metrics.csv']}
    predictions = data['predictions.csv']
    if analysis is None:
        # Also support direct execution: python excel_reports/excel_manager.py.
        project_folder = Path(__file__).resolve().parent.parent
        if str(project_folder) not in sys.path:
            sys.path.insert(0, str(project_folder))
        from excel_reports.report_extras import collect_analysis
        analysis = collect_analysis(predictions)
    overview = overview_rows(summary, metrics, len(data['verification_issues.csv']))
    prediction_table = prediction_rows(predictions, analysis)
    metric_table = metric_rows(metrics)
    matrix_table = confusion_rows(data['confusion_matrix.csv'])
    issues_table = issue_rows(data['verification_issues.csv'])
    dist_table, valid_count = distribution_rows(analysis)
    overview_percent = {i for i, r in enumerate(overview, 1)
                        if r[0] in ('Accuracy', 'FAR', 'FRR', 'Coverage')}
    metrics_percent = {i for i, r in enumerate(metric_table, 1)
                       if r[0] in ('Accuracy', 'FAR', 'FRR', 'Coverage')}
    note_rows = [
        'Scores are not calibrated probabilities.',
        'Scores may be from separate analysis.',
        'Scores do not change the main decision.',
        'Missing/invalid scores are excluded.',
    ]
    if len(predictions) < 20:
        note_rows.append('Small sample; not general performance.')
    report_sheets = [
        make_sheet_xml(overview, [32, 63], overview_percent, wrap_cols=(2,), autofilter=False),
        make_sheet_xml(prediction_table,
                       [17, 18, 20, 15, 15, 20, 21, 16, 25, 63, 23, 21, 24, 21, 48],
                       decimal_cols=(11, 14), wrap_cols=(10, 15)),
        make_sheet_xml(metric_table, [30, 25], metrics_percent),
        make_sheet_xml(matrix_table, [27, 24, 27]),
        make_sheet_xml(issues_table, [20, 35, 75], wrap_cols=(3,)),
        make_sheet_xml(dist_table, [41, 23, 26],
                       notes=note_rows, with_chart=valid_count >= 5),
    ]
    dest = run_folder / 'LVLM_Writer_Zero_Shot_Report.xlsx'
    sheet_count = len(SHEET_NAMES)
    with ZipFile(dest, 'w', ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', make_content_types(valid_count >= 5))
        z.writestr('_rels/.rels', make_relationships([
            ('rId1', 'officeDocument', 'xl/workbook.xml')]))
        z.writestr('xl/workbook.xml', make_workbook_xml())
        z.writestr('xl/_rels/workbook.xml.rels', make_relationships(
            [(f'rId{i}', 'worksheet', f'worksheets/sheet{i}.xml') for i in range(1, sheet_count+1)]
            + [(f'rId{sheet_count+1}', 'styles', 'styles.xml')] ))
        z.writestr('xl/styles.xml', make_styles_xml())
        for i, content in enumerate(report_sheets, 1):
            z.writestr(f'xl/worksheets/sheet{i}.xml', content)
        if valid_count >= 5:
            z.writestr('xl/worksheets/_rels/sheet6.xml.rels', make_relationships([
                ('rId1', 'drawing', '../drawings/drawing1.xml')]))
            z.writestr('xl/drawings/drawing1.xml', make_drawing_xml())
            z.writestr('xl/drawings/_rels/drawing1.xml.rels', make_relationships([
                ('rId1', 'chart', '../charts/chart1.xml')]))
            z.writestr('xl/charts/chart1.xml', make_chart_xml(dist_table))
    for name, rows in zip(SHEET_NAMES,
                          [overview, prediction_table, metric_table, matrix_table,
                           issues_table, dist_table]):
        print(f'Added sheet: {name} ({max(0, len(rows)-1)} rows)')
    return dest


def main():
    parser = argparse.ArgumentParser(description='LVLM-Writer Academic Excel Report')
    parser.add_argument('--run', help='Experiment folder relative to project or absolute path')
    arguments = parser.parse_args()
    project = Path(__file__).resolve().parent.parent
    try:
        report = export_excel(find_run_folder(project, arguments.run))
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit('ERROR: ' + str(error)) from error
    history = export_prompt_history_excel(project)
    print('EXCEL REPORT COMPLETED')
    print('Excel report:', report)
    print('Prompt history:', history)
    print('Original experiment CSV files were not modified')


if __name__ == '__main__':
    main()
