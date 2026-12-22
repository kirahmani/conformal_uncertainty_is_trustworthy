#!/usr/bin/env python3
"""Replace inline numerical paragraphs with proper Word tables (blue/cyan highlighted)."""

import re
import sys

with open('unpacked_v2/word/document.xml', 'r', encoding='utf-8') as f:
    xml = f.read()

# Helper: build a table row (list of cell texts)
def make_row(cells, bold=False, header=False):
    """Build a Word XML table row. All cells get cyan highlight."""
    row_parts = ['<w:tr>']
    for cell_text in cells:
        rpr = '<w:rPr><w:highlight w:val="cyan"/>'
        if bold:
            rpr += '<w:b/><w:bCs/>'
        rpr += '<w:sz w:val="20"/><w:szCs w:val="20"/>'
        rpr += '</w:rPr>'
        
        # Cell shading for header
        cell_shading = ''
        if header:
            cell_shading = '<w:shd w:val="clear" w:color="auto" w:fill="D9E2F3"/>'
        
        row_parts.append(
            f'<w:tc>'
            f'<w:tcPr><w:tcW w:w="0" w:type="auto"/>{cell_shading}</w:tcPr>'
            f'<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
            f'<w:r>{rpr}<w:t xml:space="preserve">{cell_text}</w:t></w:r>'
            f'</w:p></w:tc>'
        )
    row_parts.append('</w:tr>')
    return ''.join(row_parts)

def make_table(rows_xml, col_count):
    """Wrap rows in a table element with borders."""
    borders = (
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '</w:tblBorders>'
    )
    return (
        f'<w:tbl><w:tblPr>'
        f'<w:tblW w:w="5000" w:type="pct"/>'
        f'<w:jc w:val="center"/>'
        f'{borders}'
        f'<w:tblLook w:val="04A0"/>'
        f'</w:tblPr>'
        f'{rows_xml}'
        f'</w:tbl>'
    )

def make_caption(text):
    """Make a table caption paragraph with cyan highlight and bold 'Table N.'"""
    return (
        f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="240" w:after="120"/></w:pPr>'
        f'<w:r><w:rPr><w:b/><w:bCs/><w:highlight w:val="cyan"/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
        f'<w:t xml:space="preserve">{text}</w:t></w:r></w:p>'
    )

# ============================================================
# TABLE 5: Sensitivity analysis
# ============================================================
sensitivity_data = [
    ['Configuration', 'Steady-state fraction', 'Marginal FPR', 'Worst-phase FPR', 'Violation ratio'],
    ['rare_cycles', '87.0%', '0.054', '0.850', '17.0\u00d7'],
    ['baseline', '79.5%', '0.052', '0.652', '13.0\u00d7'],
    ['shorter_steady', '69.0%', '0.053', '0.480', '9.6\u00d7'],
    ['long_transitions', '63.3%', '0.051', '0.363', '7.2\u00d7'],
    ['frequent_cycles', '62.5%', '0.051', '0.402', '8.0\u00d7'],
]

sens_rows = make_row(sensitivity_data[0], bold=True, header=True)
for row in sensitivity_data[1:]:
    sens_rows += make_row(row)

table5_xml = make_caption('Table 5. Sensitivity of phase-conditional violations to steady-state proportion. Values are means over 4 detectors \u00d7 10 seeds per configuration.') + make_table(sens_rows, 5)

# Find and replace the sensitivity inline paragraph
sens_search = 'Sensitivity results (mean over 4 detectors'
sens_idx = xml.find(sens_search)
if sens_idx == -1:
    print("ERROR: sensitivity inline text not found")
    sys.exit(1)

# Find the full paragraph
p_start = xml.rfind('<w:p>', 0, sens_idx)
# Make sure we match <w:p> not <w:pPr etc
while p_start > 0:
    char_after = xml[p_start + 4]
    if char_after in ('>', ' ', '/'):
        break
    p_start = xml.rfind('<w:p>', 0, p_start)

p_end = xml.find('</w:p>', sens_idx) + len('</w:p>')
print(f"Sensitivity para: {p_start} to {p_end}")
xml = xml[:p_start] + table5_xml + xml[p_end:]
print("Table 5 (sensitivity) inserted")

# ============================================================
# TABLE 6: FACI comparison
# ============================================================
faci_data = [
    ['Method', 'Marginal FPR', 'Worst-phase FPR', 'Violation ratio', 'Power'],
    ['Split conformal', '0.051', '0.651', '13.0\u00d7', '0.998'],
    ['ACI (\u03b3 = 0.02)', '0.023', '0.349', '7.0\u00d7', '0.647'],
    ['FACI', '0.004', '0.061', '1.2\u00d7', '0.723'],
    ['Mondrian (oracle)', '0.054', '0.074', '1.5\u00d7', '0.998'],
]

faci_rows = make_row(faci_data[0], bold=True, header=True)
for row in faci_data[1:]:
    faci_rows += make_row(row)

table6_xml = make_caption('Table 6. Comparison of adaptive calibration methods under mixed calibration. Values are means across 4 detectors \u00d7 10 seeds.') + make_table(faci_rows, 5)

# Find and replace the FACI inline paragraph
faci_search = 'Comparison results (mixed calibration, averaged across 4 detectors'
faci_idx = xml.find(faci_search)
if faci_idx == -1:
    print("ERROR: FACI inline text not found")
    sys.exit(1)

p_start = xml.rfind('<w:p>', 0, faci_idx)
while p_start > 0:
    char_after = xml[p_start + 4]
    if char_after in ('>', ' ', '/'):
        break
    p_start = xml.rfind('<w:p>', 0, p_start)

p_end = xml.find('</w:p>', faci_idx) + len('</w:p>')
print(f"FACI para: {p_start} to {p_end}")
xml = xml[:p_start] + table6_xml + xml[p_end:]
print("Table 6 (FACI) inserted")

# ============================================================
# TABLE 7: Phase-wise sample counts
# ============================================================
counts_data = [
    ['Phase', 'Label', 'Windows (mean)'],
    ['Steady', 'Inlier', '2307'],
    ['Ramp', 'Inlier', '136'],
    ['Deploy', 'Inlier', '102'],
    ['Recovery', 'Inlier', '135'],
    ['Onset', 'Fault', '68'],
    ['Degraded', 'Fault', '422'],
    ['Total inlier', '\u2014', '2680'],
    ['Total fault', '\u2014', '490'],
]

counts_rows = make_row(counts_data[0], bold=True, header=True)
for row in counts_data[1:]:
    counts_rows += make_row(row)

table7_xml = make_caption('Table 7. Phase-wise evaluation sample counts under mixed-calibration split-conformal setting, excluding training and calibration windows.') + make_table(counts_rows, 3)

# Find and replace the counts inline paragraph
counts_search = 'Phase-wise sample counts (mean over seeds)'
counts_idx = xml.find(counts_search)
if counts_idx == -1:
    print("ERROR: counts inline text not found")
    sys.exit(1)

p_start = xml.rfind('<w:p>', 0, counts_idx)
while p_start > 0:
    char_after = xml[p_start + 4]
    if char_after in ('>', ' ', '/'):
        break
    p_start = xml.rfind('<w:p>', 0, p_start)

p_end = xml.find('</w:p>', counts_idx) + len('</w:p>')
print(f"Counts para: {p_start} to {p_end}")
xml = xml[:p_start] + table7_xml + xml[p_end:]
print("Table 7 (phase-wise counts) inserted")

# Write back
with open('unpacked_v2/word/document.xml', 'w', encoding='utf-8') as f:
    f.write(xml)

print("\nAll 3 tables inserted, inline text removed.")
