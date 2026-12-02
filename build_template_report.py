from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Project_Report_Expanded.docx"
ann = pd.read_csv(ROOT / "data" / "annotations.csv")
summary = pd.read_csv(ROOT / "outputs" / "summary.csv")
metrics = pd.read_csv(ROOT / "outputs" / "metrics.csv")
image_category = ann.groupby("image")["condition"].first().to_dict()
metrics["category"] = metrics["image"].map(image_category)


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def borders(table, color="D9D9D9"):
    tbl_pr = table._tbl.tblPr
    border = tbl_pr.first_child_found_in("w:tblBorders")
    if border is None:
        border = OxmlElement("w:tblBorders")
        tbl_pr.append(border)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        element = border.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            border.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_cell(cell, value, bold=False, color="000000", size=9):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(str(value))
    run.bold = bold
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_table(doc, headers, rows, widths=None, font_size=8):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    borders(table)
    for i, header in enumerate(headers):
        set_cell(table.rows[0].cells[i], header, bold=True, color="FFFFFF", size=font_size)
        shade(table.rows[0].cells[i], "1F4E78")
    for ri, row in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell(cells[i], value, size=font_size)
            if ri % 2 == 1:
                shade(cells[i], "F3F6F8")
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.space_before = Pt(10 if level == 1 else 6)
    p.paragraph_format.space_after = Pt(4)
    p.add_run(text)
    return p


def add_body(doc, text):
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.08
    p.add_run(text)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(5)


def add_reference(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    run = p.add_run(text)
    run.font.size = Pt(7.5)


def add_code(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.18)
    p.paragraph_format.right_indent = Inches(0.18)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.0
    for i, line in enumerate(text.strip("\n").splitlines()):
        run = p.add_run(line)
        run.font.name = "Consolas"
        run.font.size = Pt(7.5)
        if i < len(text.strip("\n").splitlines()) - 1:
            run.add_break()
    p_pr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F3F6F8")
    p_pr.append(shd)
    return p


def add_visual(doc, path, caption, width=5.4):
    if Path(path).exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_caption(doc, caption)


def metric(detector, condition, field):
    row = summary[(summary.detector == detector) & (summary.condition == condition)].iloc[0]
    return float(row[field])


condition_images = ann.groupby("condition")["image"].nunique().to_dict()
condition_faces = ann.groupby("condition").size().to_dict()
order = ["original", "brightness_contrast", "manual_histogram", "clahe"]

doc = Document()
section = doc.sections[0]
section.page_width = Inches(8.27)
section.page_height = Inches(11.69)
section.top_margin = section.bottom_margin = Inches(1.0)
section.left_margin = section.right_margin = Inches(1.0)

styles = doc.styles
styles["Normal"].font.name = "Aptos"
styles["Normal"].font.size = Pt(10)
for name in ["Title", "Heading 1", "Heading 2"]:
    styles[name].font.name = "Aptos Display" if name == "Title" else "Aptos"
    styles[name].font.color.rgb = RGBColor(0, 0, 0)
styles["Title"].font.size = Pt(23)
styles["Heading 1"].font.size = Pt(15)
styles["Heading 2"].font.size = Pt(11)

footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
footer.add_run("Digital Image Processing Project | 221015034 - 221015053 - 221015014").font.size = Pt(8)

title = doc.add_paragraph(style="Title")
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
title.add_run("Face Detection and People Counting under Challenging Imaging Conditions")
# Remove the built-in Word title rule; the reference report separates the title with whitespace.
title_ppr = title._p.get_or_add_pPr()
title_border = title_ppr.find(qn("w:pBdr"))
if title_border is not None:
    title_ppr.remove(title_border)
style_title_ppr = styles["Title"]._element.get_or_add_pPr()
style_title_border = style_title_ppr.find(qn("w:pBdr"))
if style_title_border is not None:
    style_title_ppr.remove(style_title_border)
for line in [
    "Digital Image Processing - Project Report",
    "Group members: 221015034, 221015053, 221015014",
    "Comparison of Haar Cascade and YOLOv8n-Face",
    "November 2026",
]:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(line)
doc.add_paragraph()
add_body(doc, "This report investigates how illumination and image enhancement affect face detection and people counting. The same consented group-image dataset was evaluated with a classical Haar Cascade detector and a face-specific YOLOv8n-Face model under fixed settings. The guiding question is whether an image that looks visually better always produces higher detection accuracy.")
add_body(doc, "The study is deliberately reproducible: the same 23 images, 87 manually reviewed face boxes, four image conditions and two detectors are used throughout. No detector is retrained on the project images. Instead, the project measures how fixed pretrained methods behave when the input image is left original or transformed by three documented enhancement operations.")
add_table(doc, ["Project objective", "How it is addressed"], [
    ["Compare a classical and a deep face detector", "Run Haar Cascade and YOLOv8n-Face on identical images and conditions."],
    ["Measure the effect of enhancement", "Evaluate original, brightness/contrast, manual histogram and CLAHE versions."],
    ["Evaluate detection and counting", "Report TP, FP, FN, precision, recall, F1, MAE and inference time."],
    ["Make the result verifiable", "Keep annotations, model files, source code, charts, JSON detections and the run command."],
], [2.2, 4.6], font_size=8)
doc.add_page_break()

add_heading(doc, "CONTENTS", 1)
toc_lines = [
    ("1. INTRODUCTION AND AIM", 0),
    ("2. DATASET AND ANNOTATION", 0),
    ("2.1. Dataset", 1),
    ("2.2. Annotation", 1),
    ("3. SYSTEM FLOWCHART", 0),
    ("4. IMAGE ENHANCEMENT METHODS", 0),
    ("4.1. Histogram Equalization", 1),
    ("4.2. Brightness and Contrast Adjustment", 1),
    ("4.3. Adaptive Histogram Equalization (CLAHE)", 1),
    ("5. FACE DETECTORS", 0),
    ("5.1. Viola-Jones (Haar Cascade)", 1),
    ("5.2. YOLO-Face", 1),
    ("6. EXPERIMENTAL SETTINGS", 0),
    ("7. RESULTS", 0),
    ("7.1. Baseline Results for Unprocessed Images", 1),
    ("7.2. Effect of Preprocessing Methods on Overall Performance", 1),
    ("7.3. Category-Based Performance Analysis", 1),
    ("7.4. Visual Error Analysis", 1),
    ("8. VISUAL ERROR ANALYSIS", 0),
    ("8.1. Quantitative and Technical Causes of Failures", 1),
    ("8.2. Visual Failure Cases", 1),
    ("9. DISCUSSION AND RESEARCH QUESTION", 0),
    ("9.1. Interpretation of the Research Question", 1),
    ("10. LIMITATIONS AND FUTURE IMPROVEMENTS", 0),
    ("10.1. Limitations Caused by the Small Dataset", 1),
    ("10.2. Future Improvements", 1),
    ("11. CONCLUSION", 0),
    ("12. GROUP MEMBER CONTRIBUTIONS", 0),
    ("13. LIBRARIES AND REFERENCES", 0),
    ("13.1. References", 1),
    ("14. APPENDIX: REPRODUCIBILITY", 0),
]
for line, level in toc_lines:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25 * level)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(line)
    r.bold = level == 0
    r.font.size = Pt(10)
doc.add_page_break()

add_heading(doc, "1. INTRODUCTION AND AIM", 1)
add_body(doc, "Face detection performance can change with illumination, contrast, face size, occlusion and background structure. This project compares a Viola-Jones style Haar Cascade with a pretrained YOLO model trained specifically for faces. Both detectors use the same images and the same ground-truth annotations, so the effect of the image condition can be compared quantitatively.")
add_body(doc, "The project reports detection and counting performance using true positives, false positives, false negatives, precision, recall, F1, absolute counting error, dataset-level MAE and detector inference time.")

add_heading(doc, "2. DATASET AND ANNOTATION", 1)
add_heading(doc, "2.1. Dataset", 2)
add_body(doc, f"The final dataset contains {ann.image.nunique()} original images and {len(ann)} manually reviewed visible-face boxes. The images are divided into normal lighting, low lighting and challenging conditions. The current distribution is {condition_images.get('normal', 0)} normal images, {condition_images.get('low_light', 0)} low-light images and {condition_images.get('challenging', 0)} challenging images.")
add_body(doc, "Normal images contain clearly visible faces under ordinary indoor or daylight conditions. Low-light images are dominated by night or weak artificial illumination. Challenging images contain small or distant faces, crowding, partial cropping, strong coloured lighting or occlusion. A ground-truth box is recorded for each visible face used in the evaluation.")
add_body(doc, "The dataset uses pixel coordinates in the form (x1, y1, x2, y2). Images were used for coursework with group consent; no identity labels or face-recognition operations are used.")
add_table(doc, ["Condition", "Images", "Annotated faces", "Description"], [
    ["Normal", condition_images.get("normal", 0), condition_faces.get("normal", 0), "Clear faces under ordinary lighting"],
    ["Low light", condition_images.get("low_light", 0), condition_faces.get("low_light", 0), "Night or weak artificial illumination"],
    ["Challenging", condition_images.get("challenging", 0), condition_faces.get("challenging", 0), "Small, crowded, cropped or strongly lit faces"],
    ["Total", ann.image.nunique(), len(ann), "Same labels used by both detectors"],
], [1.0, 0.8, 1.0, 3.6])
add_body(doc, "Figure 1 places one raw, unannotated image from each category side by side so that the visual difference between the three conditions is visible before any detector output is drawn. The same categories are used for the per-category analysis in Section 7.3.")
add_visual(doc, ROOT / "outputs" / "dataset_overview.png", "Figure 1. Representative raw image from each dataset category; image and face counts are taken directly from annotations.csv.", 6.1)

add_heading(doc, "2.2. Annotation and Visual Verification", 2)
add_body(doc, "The following previews show the annotation principle used during the project. The red rectangle is the manually reviewed ground-truth region; blue rectangles are Haar Cascade predictions and green rectangles are YOLO predictions. The detector rectangle is drawn slightly inside the ground-truth rectangle so overlapping results remain visible. Figures 2-4 use the YOLO preview because it is clearer at the report size; Haar previews appear in Sections 7.6 and 8.2.")
add_visual(doc, ROOT / "tight_previews" / "Ekran_görüntüsü_2026-11-21_191116_png_yolo.jpg", "Figure 2. Normal-condition example with ground truth and YOLO prediction.", 4.4)
add_visual(doc, ROOT / "tight_previews" / "Ekran_görüntüsü_2026-11-21_191128_png_yolo.jpg", "Figure 3. Challenging-condition example with multiple faces and overlapping visual evidence.", 4.4)
add_visual(doc, ROOT / "tight_previews" / "Ekran_görüntüsü_2026-11-21_191133_png_yolo.jpg", "Figure 4. Low-light example used for condition-based comparison.", 4.4)

add_heading(doc, "2.2.1. Low-Light Histogram Example", 3)
add_body(doc, "The selected low-light group photograph is used as a focused example because its dark background and warm illumination make the effect of each enhancement method easy to observe. The four panels are produced by the same functions used in the experiment: original pixels, fixed brightness/contrast adjustment (alpha=1.20, beta=15), the projectâ€™s manual cumulative-distribution histogram equalization and CLAHE (clipLimit=2.0, tileGridSize=8 x 8). Histograms are calculated from grayscale versions of the source image without the red/green preview rectangles, so the plot describes the photograph rather than the annotation overlay.")
histogram_figure = ROOT / "outputs" / "image_copy_2_histogram_analysis.png"
add_visual(doc, histogram_figure, "Figure 5. Selected low-light image and its grayscale histograms for the four project conditions.", 5.9)
add_body(doc, "In the original panel, a large portion of the histogram is concentrated toward low pixel values because of the dark background. Brightness/contrast moves the distribution toward higher values and increases separation between dark and bright regions. Manual histogram equalization spreads the cumulative distribution across a wider intensity range, while CLAHE improves local contrast without applying one global remapping to the entire image. The visual change is useful for interpretation, but the detector scores in Section 7 remain the final quantitative test.")

add_heading(doc, "2.2.2. Annotation Procedure and Quality Control", 3)
add_body(doc, "Each image was opened and reviewed individually. A box was drawn around every visible face used in the experiment, with coordinates recorded in pixels. The boxes were tightened around the face/head region after visual review so that detector evaluation would not be artificially penalized by unnecessarily large background regions. Images intentionally removed from the final data set were kept outside data/images and are not referenced by annotations.csv.")
add_table(doc, ["Control", "Verification performed"], [
    ["File consistency", "Every annotated image exists in data/images; no missing image reference remains."],
    ["Category balance", "8 normal, 8 low-light and 7 challenging images are represented."],
    ["Box validity", "Coordinates are stored as x1,y1,x2,y2 and used by both detectors."],
    ["Visual output", "Tight preview files are generated for Haar and YOLO for every image."],
], [1.7, 5.1], font_size=8)

add_heading(doc, "3. SYSTEM FLOWCHART", 1)
flow = ROOT / "FLOWCHART.png"
if flow.exists():
    doc.add_picture(str(flow), width=Inches(5.9))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, "Figure 6. Reproducible project workflow from dataset preparation to evaluation.")
add_body(doc, "Figure 6 summarizes the one-directional workflow. The 23 images and 87 face boxes enter the ground-truth review, the four image conditions are generated from the same source pixels, both detectors receive identical inputs, and all predictions are scored with the same IoU matching rule.")
add_table(doc, ["File", "Project step", "What it does"], [
    ["src/image_processing.py", "Image enhancement", "Brightness/contrast, manual histogram equalization and CLAHE"],
    ["src/run_experiment.py", "Detection and comparison", "Runs both detectors on all four image conditions"],
    ["src/evaluation.py", "Performance evaluation", "IoU matching and TP/FP/FN-derived metrics"],
    ["src/make_previews.py", "Visual verification", "Draws ground truth and detector boxes on preview images"],
    ["build_report.py", "Report generation", "Builds tables, charts and the report document"],
], [2.0, 1.4, 3.0])

add_heading(doc, "3.1 Data Flow", 2)
add_body(doc, "The experiment follows a single controlled path. annotations.csv is grouped by image, each image is read with a Unicode-safe OpenCV routine, and the same original pixel array is passed through four conditions. Each condition is evaluated independently by both detectors. Predictions are matched to the stored boxes, then raw per-image records are aggregated into metrics.csv and summary.csv. detections.json preserves the predicted coordinates for later inspection.")
add_code(doc, "annotations.csv -> grouped ground truth\n                 |\nimage -> original / brightness_contrast / manual_histogram / clahe\n                 |\n        Haar Cascade + YOLOv8n-Face\n                 |\n      IoU matching at threshold 0.50\n                 |\nmetrics.csv + summary.csv + detections.json")

add_heading(doc, "3.2 Command-Line Interface", 2)
add_body(doc, "The main program does not depend on a notebook or a hidden graphical interface. Its paths are explicit command-line arguments, which makes the same run possible on another computer after installing requirements.txt and placing the model files in models/.")
add_code(doc, "python src/run_experiment.py --images data/images --annotations data/annotations.csv --output outputs")

add_heading(doc, "3.3 Implementation Responsibilities", 2)
add_table(doc, ["Module", "Input", "Output / responsibility"], [
    ["image_processing.py", "BGR image", "Three deterministic enhancement functions."],
    ["run_experiment.py", "Images, annotations, weights", "Detector predictions, timing and aggregated CSV/JSON files."],
    ["evaluation.py", "Ground-truth and predicted boxes", "IoU, greedy one-to-one matching and classification metrics."],
    ["make_previews.py", "Image, annotations and detections", "Readable visual overlays for manual quality control."],
], [1.6, 1.8, 2.8], font_size=8)

add_heading(doc, "3.4. File-by-File Technical Documentation", 2)
add_body(doc, "The project is organized as a small command-line experiment rather than as one monolithic script. The separation is important: image transformations are defined independently, detector execution is centralized in run_experiment.py, evaluation is isolated in evaluation.py, and visual inspection is handled by the preview generator. The following subsections document the actual files included in the project package.")

add_heading(doc, "3.4.1. src/image_processing.py", 3)
add_body(doc, "Libraries: OpenCV and NumPy. This module contains the three deterministic image transformations used by every experiment run: brightness_contrast, manual_histogram_equalization and clahe. It accepts a BGR NumPy image and returns a new transformed image. It does not detect faces, load models or calculate metrics, which keeps enhancement logic testable and reusable.")
add_code(doc, "def brightness_contrast(image, alpha=1.20, beta=15):\n    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)\n\ndef clahe(image):\n    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)\n    l, a, b = cv2.split(lab)\n    enhanced = cv2.createCLAHE(\n        clipLimit=2.0, tileGridSize=(8, 8)).apply(l)\n    return cv2.cvtColor(cv2.merge((enhanced, a, b)),\n                        cv2.COLOR_LAB2BGR)")
add_body(doc, "The function-level design is deliberate. Each transformation has a fixed default configuration, so the same operation can be called for every image and condition without hidden state. The manual histogram function handles both grayscale and colour input; for colour images, it operates on luminance rather than independently changing the colour channels.")

add_heading(doc, "3.4.2. src/run_experiment.py", 3)
add_body(doc, "Libraries: argparse, json, sys, time, pathlib, OpenCV, NumPy, pandas and Ultralytics. This is the experiment driver. It parses the image, annotation, output and model paths; groups annotations by image; loads the Haar cascade and YOLO weights; applies four transformations; runs both detectors; measures detector inference time; calls match_and_score; and writes metrics.csv, summary.csv and detections.json.")
add_code(doc, "transforms = {\n    'original': lambda x: x,\n    'brightness_contrast': brightness_contrast,\n    'manual_histogram': manual_histogram_equalization,\n    'clahe': clahe,\n}\nfor image_name, gt in gt_by_image.items():\n    image = read_image_unicode(args.images / image_name)\n    for condition, transform in transforms.items():\n        processed = transform(image)\n        for detector in ('haar', 'yolo'):\n            # predict, time and score the same image condition\n            ...")
add_body(doc, "The code uses a nested image-condition-detector loop. This means that the comparison is controlled: an image is not assigned to a different detector or a different annotation file. The Unicode-safe reader uses np.fromfile and cv2.imdecode, which is important for the Turkish characters present in several Windows filenames.")

add_heading(doc, "3.4.3. src/evaluation.py", 3)
add_body(doc, "Libraries: Python typing only. The module implements IoU and match_and_score without relying on an external detection-evaluation package. IoU computes intersection area divided by union area. Candidate ground-truth/prediction pairs are sorted from highest to lowest IoU, then accepted greedily only if the value is at least 0.50 and neither box has already been matched.")
add_code(doc, "def iou(a, b):\n    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)\n    union = area_a + area_b - inter\n    return inter / union if union else 0.0\n\nfp, fn = len(pred) - tp, len(gt) - tp\ncount_error = abs(len(pred) - len(gt))")

add_heading(doc, "3.4.4. src/make_previews.py and the Preview Workflow", 3)
add_body(doc, "Libraries: OpenCV, NumPy, pandas, pathlib and JSON-related utilities. This module is used for visual verification rather than for the numerical experiment. It reads the stored annotations and detections, draws the ground-truth rectangles and detector rectangles, and exports readable JPEG previews. The red/green overlays are evidence for error analysis; they are not fed back into the histogram or detector calculation.")

add_heading(doc, "3.4.5. tools/create_histogram_figure.py and tools/validate_manual_histogram.py", 3)
add_body(doc, "The histogram figure script uses the same image_processing functions as the experiment and creates the four-panel low-light example included in this report. The dataset overview and enhancement comparison figures (Figures 1 and 7) are produced by tools/create_dataset_overview.py and tools/create_enhancement_figure.py; the first reads the category counts directly from annotations.csv, and the second applies the experiment functions to one dark photograph. The validation script is separate from the experiment: it compares the project-written luminance equalization against cv2.equalizeHist on all 23 images and reports maximum difference and pixel equality. This separation ensures that the ready-made function is a verification reference, not the method used to generate experiment inputs.")

add_heading(doc, "3.4.6. Configuration, Models and Generated Data", 3)
add_table(doc, ["Artifact", "Role in the project", "Integrity check"], [
    ["requirements.txt", "Pins the main Python package families and prevents undocumented dependencies.", "Includes NumPy, pandas, OpenCV, Ultralytics, matplotlib and python-docx."],
    ["models/haarcascade_frontalface_default.xml", "Classical frontal-face detector configuration.", "Loaded by OpenCV CascadeClassifier."],
    ["models/yolov8n-face.pt", "Face-specific one-class YOLO weights.", "Loaded by Ultralytics from the project model path."],
    ["data/annotations.csv", "Manually reviewed ground truth in pixel coordinates.", "87 rows and 23 unique image names."],
    ["outputs/", "Metrics, predictions and charts produced by the run.", "184 image-condition-detector records."],
], [2.0, 3.3, 1.7], font_size=7)

add_heading(doc, "4. IMAGE ENHANCEMENT METHODS", 1)
add_heading(doc, "4.1. Histogram Equalization", 2)
add_body(doc, "Histogram equalization is implemented manually: a 256-bin histogram is computed, the cumulative distribution function is formed, and a lookup table remaps luminance values. No ready-made equalization function is called. For colour images, only the luminance channel is equalized in YCrCb space. This operation spreads crowded intensity values and is especially informative for the selected low-light image.")
add_heading(doc, "4.1.1. Histogram Equalization Using Our Own Code", 3)
add_body(doc, "The project requirement was satisfied by implementing the equalization logic ourselves rather than calling cv2.equalizeHist inside the experiment. First, np.bincount counts how many pixels have each value from 0 to 255; ravel() treats the image as one long vector. Then cumsum() forms the cumulative distribution function (CDF), where cdf(v) is the number of pixels with value less than or equal to v. The first non-zero cumulative value is cdf_min. Finally, a lookup table maps every old value to its new value and lut[gray] applies the mapping without a Python loop.")
add_code(doc, "hist = np.bincount(y.ravel(), minlength=256).astype(np.float64)\ncdf = hist.cumsum()\nnonzero = np.flatnonzero(hist)\ncdf_min = cdf[nonzero[0]]\nlut = np.round((cdf - cdf_min) * 255.0 / (cdf[-1] - cdf_min))\nlut = np.clip(lut, 0, 255).astype(np.uint8)\nresult = lut[y]")
add_table(doc, ["Value v", "hist", "cdf", "Formula result", "New value"], [
    ["50", "2", "2", "(2-2)/(4-2) x 255 = 0", "0"],
    ["60", "1", "3", "(3-2)/(4-2) x 255 = 127.5", "128"],
    ["70", "1", "4", "(4-2)/(4-2) x 255 = 255", "255"],
], [0.8, 0.7, 0.7, 3.0, 0.9], font_size=8)
add_body(doc, "For the four-pixel example [50, 50, 60, 70], the original values occupy only the interval 50â€“70. After the lookup-table mapping, they are distributed across 0, 128 and 255. For colour photographs, the code converts BGR to YCrCb, equalizes only the Y brightness channel and converts back. Cr and Cb are preserved so skin colours are not changed by independently equalizing the blue, green and red channels.")
add_body(doc, "As a verification step, the manual implementation was compared with OpenCV's cv2.equalizeHist reference on all 23 project images. The test covered 22,006,224 pixels: the maximum absolute difference was 0, all pixels were equal (100.000000%), and 0 images differed. This comparison is only a validation check; the experiment itself uses the project-written histogram function.")
add_heading(doc, "4.2. Brightness and Contrast Adjustment", 2)
add_body(doc, "Brightness and contrast adjustment uses alpha=1.20 and beta=15. The fixed transformation increases the contrast scale and adds a constant brightness offset before the detector is called. It is intentionally kept deterministic so that any metric change can be attributed to the transformation rather than to changing parameters between images.")
add_heading(doc, "4.3. Adaptive Histogram Equalization (CLAHE)", 2)
add_body(doc, "CLAHE is applied to the luminance channel with clipLimit=2.0 and an 8 x 8 tile grid. Unlike global histogram equalization, CLAHE works on local regions and limits excessive amplification. It can reveal local facial structure in uneven illumination, but it can also emphasize local background texture; therefore its effect is measured rather than assumed to be beneficial.")
add_body(doc, "Figure 7 shows the four conditions applied to the same dark outdoor photograph with the exact functions and parameters used in the experiment. Brightness/contrast raises the overall level and can wash out the lamp highlights; manual equalization spreads the luminance values over the full range; CLAHE increases local contrast and makes background structures more prominent. The figure therefore illustrates why a visually brighter result is not automatically a better detector input; whether detection improves is answered by the metrics in Section 7.")
add_visual(doc, ROOT / "outputs" / "enhancement_comparison.png", "Figure 7. The same low-light image under the four evaluated conditions, produced by the project functions with fixed parameters.", 5.6)

add_heading(doc, "5. FACE DETECTORS", 1)
add_heading(doc, "5.1. Viola-Jones (Haar Cascade)", 2)
add_body(doc, "The classical detector uses OpenCV's haarcascade_frontalface_default.xml. The image is converted to grayscale and detectMultiScale searches for faces at multiple scales. The fixed parameters are scaleFactor=1.10, minNeighbors=5 and minSize=(24, 24).")
add_heading(doc, "5.2. YOLO-Face", 2)
add_body(doc, "The deep detector uses YOLOv8n-Face from the lindevs/yolov8-face release 1.0.1. It is a one-class face detector trained on WIDERFace. The generic YOLO person class is not used. The fixed confidence threshold is 0.25 and inference runs through Ultralytics on the CPU.")

add_heading(doc, "5.3. Haar Cascade Theory and Implementation", 2)
add_body(doc, "The Viola-Jones family represents a detection window through simple Haar-like rectangular contrasts, such as the difference between a bright forehead region and a darker eye region. Integral images make rectangular sums fast: an integral-image value at (x,y) stores the sum of all pixels above and to the left. Four table lookups can then produce the sum of any axis-aligned rectangle, allowing many candidate features to be evaluated efficiently.")
add_body(doc, "AdaBoost selects and weights weak rectangular features to form stronger stages. The cascade arranges stages from inexpensive to expensive: most non-face windows are rejected early, while only promising windows reach later stages. In our implementation, the grayscale image is passed to detectMultiScale with scaleFactor=1.10, minNeighbors=5 and minSize=(24,24). The detector returns x,y,w,h; the project converts this representation to x1,y1,x2,y2 before evaluation.")
add_code(doc, "boxes = cascade.detectMultiScale(\n    gray, scaleFactor=1.1, minNeighbors=5,\n    minSize=(24, 24))\nreturn [(int(x), int(y), int(x + w), int(y + h))\n        for x, y, w, h in boxes]")

add_heading(doc, "5.4. YOLOv8n-Face Theory and Implementation", 2)
add_body(doc, "YOLO is a one-stage convolutional detector: the image is processed by a neural network and candidate bounding boxes, objectness/confidence values and class predictions are produced in one inference pipeline. The face-specific weights used here contain one face class and are not the generic COCO person detector. The model therefore answers the intended questionâ€”where are faces?â€”rather than the different question of where are people?")
add_body(doc, "For each candidate, the confidence threshold removes predictions below 0.25. Ultralytics also performs the model's post-processing, including suppression of highly overlapping duplicate candidates. The project then converts the selected xyxy coordinates to integer pixel coordinates. The experiment does not fine-tune the weights, so all images are evaluation images and there is no train/test split claim in this report.")
add_code(doc, "def yolo_detector(image, model):\n    result = model.predict(image, conf=0.25,\n                           verbose=False)[0]\n    return [tuple(map(int, box.xyxy[0].tolist()))\n            for box in result.boxes]")

add_heading(doc, "5.5. Detector Comparison", 2)
add_table(doc, ["Property", "Haar Cascade", "YOLOv8n-Face"], [
    ["Representation", "Hand-designed Haar-like contrasts and cascade stages", "Learned convolutional features and one-stage predictions"],
    ["Input in this project", "Grayscale transformed image", "Colour BGR transformed image"],
    ["Main fixed setting", "scaleFactor=1.10, minNeighbors=5, minSize=24x24", "confidence=0.25"],
    ["Strength", "Lightweight classical baseline and easy to inspect", "Face-specific learned representation and better robustness to varied appearance"],
    ["Risk", "Sensitive to scale, pose, illumination and background texture", "Depends on model quality and has higher model/runtime complexity"],
], [1.4, 2.5, 2.5], font_size=7)

add_heading(doc, "6. EXPERIMENTAL SETTINGS", 1)
add_table(doc, ["Parameter", "Value", "Purpose"], [
    ["Haar scaleFactor", "1.10", "Image-pyramid scale step"],
    ["Haar minNeighbors", "5", "Required agreeing detection windows"],
    ["Haar minSize", "24 x 24", "Smallest searched face"],
    ["YOLO confidence", "0.25", "Minimum confidence for a face box"],
    ["IoU threshold", "0.50", "Required one-to-one match"],
    ["Brightness/contrast", "alpha=1.20, beta=15", "Fixed pixel transformation"],
    ["CLAHE", "clipLimit=2.0, tileGridSize=(8,8)", "Local contrast enhancement"],
    ["Randomness", "No training; inference only", "No stochastic training step"],
], [2.0, 2.0, 2.4])

add_heading(doc, "6.1. IoU Matching and Evaluation", 2)
add_body(doc, "Every predicted box is compared with every ground-truth box using Intersection over Union. Candidate pairs are sorted by IoU and accepted greedily when IoU is at least 0.50 and neither box has been used. This gives one-to-one matching. TP, FP and FN are summed for each detector and condition; precision, recall and F1 are then calculated. Absolute counting error is the absolute difference between predicted and actual face counts, and MAE is the mean counting error over the images. The measured time is detector inference time only.")

add_heading(doc, "6.2. Metric Definitions", 2)
add_code(doc, "IoU = intersection(box_gt, box_pred) / union(box_gt, box_pred)\nprecision = TP / (TP + FP)\nrecall = TP / (TP + FN)\nF1 = 2 * precision * recall / (precision + recall)\ncount_error = |number_of_predictions - number_of_ground_truth_boxes|\nMAE = mean(count_error over images)")
add_body(doc, "A true positive therefore requires both a detector prediction and sufficient spatial agreement with an unused ground-truth box. A prediction that is visually near a face but has IoU below 0.50 is counted as a false positive, while an unmatched annotation is a false negative. This makes the evaluation stricter and more informative than comparing only the number of detected boxes.")

add_heading(doc, "6.3. Important Code Decisions", 2)
add_body(doc, "The code disables OpenCL and sets OpenCV to use a controlled thread configuration so that timing is less affected by uncontrolled runtime settings. Windows filenames containing Turkish characters are read through NumPy byte loading and cv2.imdecode, avoiding failures that can occur with direct cv2.imread calls. The YOLO model is loaded from models/yolov8n-face.pt and the generic person class is never substituted for a face detector.")
add_code(doc, "def read_image_unicode(path: Path):\n    data = np.fromfile(str(path), dtype=np.uint8)\n    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None\n\nresult = model.predict(image, conf=0.25, verbose=False)[0]")

add_heading(doc, "6.4. Reproducible Output Files", 2)
add_table(doc, ["File", "Meaning"], [
    ["outputs/metrics.csv", "One record per image, condition and detector, including timing and raw metrics."],
    ["outputs/summary.csv", "Dataset-level aggregate metrics used for the report tables and charts."],
    ["outputs/detections.json", "Predicted box coordinates for visual inspection or future analysis."],
    ["outputs/dataset_overview.png", "Representative raw image and counts for each dataset category."],
    ["outputs/enhancement_comparison.png", "One low-light image under all four evaluated conditions."],
    ["outputs/haar_performance.png", "Haar F1 and MAE comparison chart."],
    ["outputs/yolo_performance.png", "YOLO F1 and MAE comparison chart."],
], [2.2, 4.4], font_size=8)

add_heading(doc, "6.5. Controlled Experimental Protocol", 2)
add_body(doc, "The complete factorial design contains 23 images x 4 image conditions x 2 detectors = 184 per-image records. The original image is used as the baseline. The three transformed versions are generated from the same source pixels, not from separately saved or manually edited copies. Each detector sees the same condition, and each prediction is evaluated against the same ground-truth boxes for that source image.")
add_table(doc, ["Stage", "Operation", "Stored evidence"], [
    ["1", "Read image and group annotation rows by filename.", "data/annotations.csv and source images"],
    ["2", "Generate original, brightness/contrast, manual histogram and CLAHE versions.", "Transformation functions and histogram figure"],
    ["3", "Run Haar and YOLO on every condition.", "detections.json and per-image timing"],
    ["4", "Match boxes at IoU >= 0.50.", "TP, FP, FN and count_error in metrics.csv"],
    ["5", "Aggregate by detector and condition.", "summary.csv and performance charts"],
], [0.5, 3.8, 2.3], font_size=8)

add_heading(doc, "6.6. Timing and Hardware Interpretation", 2)
add_body(doc, "The timer starts immediately before detector inference and stops immediately afterward. It therefore measures detector execution rather than image reading, enhancement, annotation loading or report generation. The first YOLO call on the original condition can include model initialization effects; this is why the report interprets timing as a measured CPU comparison, not as a universal hardware benchmark. No training time is reported because the project evaluates pretrained weights only.")

add_heading(doc, "6.7. Reproducibility Checklist", 2)
add_table(doc, ["Check", "Verified project state"], [
    ["Dataset count", "23 images in data/images and 87 annotation rows."],
    ["Category counts", "8 normal, 8 low_light and 7 challenging images."],
    ["Reference integrity", "No annotation row points to a missing image."],
    ["Models", "Haar XML and YOLOv8n-face weights are included in models/."],
    ["Outputs", "metrics.csv, summary.csv, detections.json and charts are included."],
    ["Run command", "python src/run_experiment.py --images data/images --annotations data/annotations.csv --output outputs"],
], [1.7, 4.9], font_size=8)

best_haar = summary[summary.detector == "haar"].sort_values("F1", ascending=False).iloc[0]
best_yolo = summary[summary.detector == "yolo"].sort_values("F1", ascending=False).iloc[0]
best_yolo_mae = summary[summary.detector == "yolo"].sort_values("MAE").iloc[0]
add_heading(doc, "7. RESULTS", 1)
add_heading(doc, "7.1. Baseline Results for Unprocessed Images", 2)
add_body(doc, "The baseline is the original condition before brightness/contrast adjustment, manual histogram equalization or CLAHE. It is the reference point for deciding whether an enhancement improves or reduces detector performance. The baseline table below uses the original condition only; therefore, it does not mix preprocessing effects into the starting comparison.")
baseline_rows = []
for detector in ["haar", "yolo"]:
    row = summary[(summary.detector == detector) & (summary.condition == "original")].iloc[0]
    baseline_rows.append([detector.upper(), int(row.TP), int(row.FP), int(row.FN), f"{row.precision:.3f}", f"{row.recall:.3f}", f"{row.F1:.3f}", f"{row.MAE:.3f}", f"{row.mean_time_ms:.1f}"])
add_table(doc, ["Detector", "TP", "FP", "FN", "Precision", "Recall", "F1", "MAE", "Time ms"], baseline_rows, [0.75, 0.4, 0.4, 0.4, 0.7, 0.65, 0.5, 0.5, 0.65], font_size=7)

add_heading(doc, "7.2. Effect of Preprocessing Methods on Overall Performance", 2)
add_body(doc, "The four-condition result table below shows how each fixed transformation changes the aggregate result relative to the baseline. An increase in brightness or contrast is not interpreted as an automatic accuracy gain; the detector metrics and the people-counting error are evaluated together.")
add_table(doc, ["Detector", "Condition with best F1", "Best F1", "Condition with lowest MAE", "Lowest MAE"], [
    ["HAAR", best_haar.condition, f"{best_haar.F1:.3f}", summary[summary.detector == "haar"].sort_values("MAE").iloc[0].condition, f"{summary[summary.detector == 'haar'].MAE.min():.3f}"],
    ["YOLO", best_yolo.condition, f"{best_yolo.F1:.3f}", best_yolo_mae.condition, f"{best_yolo_mae.MAE:.3f}"],
], [1.0, 1.8, 0.7, 1.8, 0.8], font_size=8)

add_heading(doc, "7.3. Category-Based Performance Analysis", 2)
add_body(doc, "The category analysis uses the original condition and groups per-image records by the dataset label: normal, low_light or challenging. This separates the image category from the enhancement condition and makes it possible to discuss whether the detectors behave differently on the three groups.")
category_rows = []
for category in ["normal", "low_light", "challenging"]:
    for detector in ["haar", "yolo"]:
        g = metrics[(metrics.category == category) & (metrics.detector == detector) & (metrics.condition == "original")]
        if len(g):
            tp, fp, fn = g[["TP", "FP", "FN"]].sum()
            precision = tp / (tp + fp) if tp + fp else 0
            recall = tp / (tp + fn) if tp + fn else 0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
            category_rows.append([category.replace("_", " ").title(), detector.upper(), len(g), int(tp), int(fp), int(fn), f"{precision:.3f}", f"{recall:.3f}", f"{f1:.3f}", f"{g.count_error.mean():.3f}"])
add_table(doc, ["Category", "Detector", "Images", "TP", "FP", "FN", "Prec.", "Recall", "F1", "MAE"], category_rows, [1.0, 0.7, 0.5, 0.4, 0.4, 0.4, 0.55, 0.55, 0.45, 0.5], font_size=7)

add_heading(doc, "7.4. Visual Error Analysis", 2)
add_body(doc, "The red ground-truth rectangles, blue Haar rectangles and green YOLO rectangles in the preview figures are used as a visual sanity check for the numerical labels. A missed small face is a false negative, a background rectangle is a false positive, and a box with insufficient overlap can become an unmatched prediction even if it appears close to the face. The low-light histogram figure and the Haar/YOLO preview pairs should therefore be read together with the TP/FP/FN table.")
result_rows = []
for _, row in summary.sort_values(["detector", "condition"]).iterrows():
    result_rows.append([row.detector.upper(), row.condition, int(row.TP), int(row.FP), int(row.FN), f"{row.precision:.3f}", f"{row.recall:.3f}", f"{row.F1:.3f}", f"{row.MAE:.3f}", f"{row.mean_time_ms:.1f}"])
add_table(doc, ["Detector", "Condition", "TP", "FP", "FN", "Prec.", "Recall", "F1", "MAE", "Time ms"], result_rows, [0.62, 1.35, 0.35, 0.35, 0.35, 0.55, 0.55, 0.45, 0.5, 0.65], font_size=7)
add_caption(doc, "Table 2. Dataset-level detection, counting and inference-time results.")

for figure_number, detector in zip((8, 9), ["haar", "yolo"]):
    chart = ROOT / "outputs" / f"{detector}_performance.png"
    if chart.exists():
        doc.add_picture(str(chart), width=Inches(5.9))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_caption(doc, f"Figure {figure_number}. {detector.upper()} F1 and MAE across the four image conditions.")

best_haar = summary[summary.detector == "haar"].sort_values("F1", ascending=False).iloc[0]
best_yolo = summary[summary.detector == "yolo"].sort_values("F1", ascending=False).iloc[0]
best_yolo_mae = summary[summary.detector == "yolo"].sort_values("MAE").iloc[0]
add_body(doc, f"Haar's highest aggregate F1 is {best_haar.F1:.3f} on the {best_haar.condition.replace('_', ' ')} condition. YOLO's highest F1 is {best_yolo.F1:.3f} on {best_yolo.condition.replace('_', ' ')}, while its lowest MAE is {best_yolo_mae.MAE:.3f} on {best_yolo_mae.condition.replace('_', ' ')}. YOLO is faster than Haar in these CPU measurements, although the first original-image inference is affected by model initialization and should be interpreted with that limitation.")

add_heading(doc, "7.5. Overall Detector Summary", 2)
add_table(doc, ["Detector", "Mean F1", "Mean precision", "Mean recall", "Mean MAE", "Interpretation"], [
    ["Haar", f"{summary[summary.detector == 'haar'].F1.mean():.3f}", f"{summary[summary.detector == 'haar'].precision.mean():.3f}", f"{summary[summary.detector == 'haar'].recall.mean():.3f}", f"{summary[summary.detector == 'haar'].MAE.mean():.3f}", "Sensitive to scale, illumination and background texture."],
    ["YOLO", f"{summary[summary.detector == 'yolo'].F1.mean():.3f}", f"{summary[summary.detector == 'yolo'].precision.mean():.3f}", f"{summary[summary.detector == 'yolo'].recall.mean():.3f}", f"{summary[summary.detector == 'yolo'].MAE.mean():.3f}", "More stable across conditions and better for counting in this set."],
], [0.8, 0.8, 1.0, 0.8, 0.8, 2.8], font_size=8)

add_heading(doc, "7.6. Visual Detector Comparison", 2)
add_body(doc, "The visual comparison below uses a challenging image with three annotated faces, where the two detectors behave differently. Red rectangles indicate manually reviewed ground truth, blue rectangles indicate Haar predictions and green rectangles indicate YOLO predictions. On this image Haar detects only one of the three faces, while YOLO detects all three, which connects the aggregate numerical difference to the actual spatial behaviour of the detectors.")
add_visual(doc, ROOT / "tight_previews" / "Ekran_görüntüsü_2026-11-21_191236_png_haar.jpg", "Figure 10. Haar preview on a challenging image; two of the three annotated faces are missed.", 4.2)
add_visual(doc, ROOT / "tight_previews" / "Ekran_görüntüsü_2026-11-21_191236_png_yolo.jpg", "Figure 11. YOLO preview on the same image; all three annotated faces are detected.", 4.2)

add_heading(doc, "7.7. Interpretation of Numerical Results", 2)
add_body(doc, "The aggregate results should be read at dataset level rather than as a claim that every individual image is solved equally well. TP, FP and FN show the spatial matching outcome across all images in a condition. F1 balances precision and recall, whereas MAE focuses only on the people-counting question. Inference time is reported to show the computational trade-off, but it is hardware- and initialization-dependent and is not treated as an accuracy measure.")

add_heading(doc, "8. VISUAL ERROR ANALYSIS", 1)
add_heading(doc, "8.1. Quantitative and Technical Causes of Failures", 2)
add_body(doc, "The main false-negative risk is a small or partially occluded face. Haar features require a sufficiently clear frontal pattern, so a profile face, a face hidden by another person or a face occupying only a small number of pixels can be missed. YOLO can also miss faces when the visible region is extremely small or heavily blocked, but its learned representation is less dependent on a single frontal feature arrangement.")
add_body(doc, "False positives arise when background edges, clothing texture or high-contrast objects resemble facial structure. Enhancement may increase this risk because it changes local contrast for both the real face and the background. This explains why a visually brighter image is not automatically a numerically better image for every detector.")
add_table(doc, ["Error type", "Likely cause in this project", "Metric effect"], [
    ["False negative", "Small, cropped, occluded or very dark face", "Recall decreases; F1 decreases"],
    ["False positive", "Background texture or enhancement artifact", "Precision decreases; F1 decreases"],
    ["Count error", "Under-counting or duplicate detections", "MAE increases"],
    ["Low IoU match", "Box is near the face but not tight enough", "TP becomes FP plus FN at threshold 0.50"],
], [1.4, 3.3, 1.8], font_size=8)

add_heading(doc, "8.2. Visual Failure Cases", 2)
add_body(doc, "The following gallery uses actual project previews rather than illustrative stock images. Red rectangles are manually reviewed ground truth, blue rectangles are Haar predictions and green rectangles are YOLO predictions. The first pair is a crowded challenging scene with many small background faces; the second pair is a dark night scene with five annotated faces. On the crowded scene Haar obtains 10 TP, 2 FP and 5 FN, while YOLO obtains 12 TP, 2 FP and 3 FN. On the night scene Haar obtains 4 TP, 2 FP and 1 FN, while YOLO obtains 5 TP with no false positives or misses. The gallery is therefore paired directly with the per-image evidence behind the aggregate metrics: a visual miss is one example of the false-negative and localization mechanisms summarized in the table above.")
add_visual(doc, ROOT / "tight_previews" / "WhatsApp_Image_2026-11-23_at_17_46_05_(1)_jpeg_haar.jpg", "Figure 12. Haar output on a crowded challenging scene with many small faces.", 5.2)
add_visual(doc, ROOT / "tight_previews" / "WhatsApp_Image_2026-11-23_at_17_46_05_(1)_jpeg_yolo.jpg", "Figure 13. YOLO output on the same crowded challenging scene.", 5.2)
add_visual(doc, ROOT / "tight_previews" / "WhatsApp_Image_2026-11-21_at_19_31_06_jpeg_haar.jpg", "Figure 14. Haar output on a dark night scene with five annotated faces.", 5.2)
add_visual(doc, ROOT / "tight_previews" / "WhatsApp_Image_2026-11-21_at_19_31_06_jpeg_yolo.jpg", "Figure 15. YOLO output on the same dark night scene.", 5.2)

add_heading(doc, "9. DISCUSSION AND RESEARCH QUESTION", 1)
add_body(doc, "The results show that visual enhancement and detector accuracy are related but not identical. YOLO remains comparatively stable across the four conditions because the model was trained specifically for face detection on varied face appearances. Haar is more sensitive to illumination and local texture: an enhancement can make facial edges clearer, but it can also strengthen patterns in clothes, furniture or background structures that resemble Haar features.")
add_heading(doc, "9.1. Interpretation of the Research Question", 2)
add_body(doc, "The research question is: Does an image that looks visually better always produce higher face-detection accuracy? Our experiment supports a cautious no. Brightness/contrast, manual histogram equalization and CLAHE can make a dark image easier for a person to inspect, but they also change background edges, clothing texture and local intensity distributions. A detector responds to its learned or hand-designed features, not to human visual preference alone. Therefore, improvement should be established from precision, recall, F1 and counting error rather than from appearance alone.")
add_body(doc, "In this dataset, YOLO's strongest aggregate F1 is obtained under manual histogram equalization, while its lowest counting error is obtained under CLAHE. Haar has a different best condition. This difference is exactly why the report evaluates all four conditions for both detectors instead of declaring one universal best enhancement.")

add_heading(doc, "10. LIMITATIONS AND FUTURE IMPROVEMENTS", 1)
add_heading(doc, "10.1. Limitations Caused by the Small Dataset", 2)
add_body(doc, "The project contains 23 images, 87 manually reviewed face boxes and three categories. This is sufficient for a controlled coursework comparison but not for a statistically general claim about all cameras, environments or populations. The category counts are also not perfectly equal: normal has 8 images, low_light has 8 and challenging has 7. A single image with several faces can contribute many annotations, so image count and face count should not be confused.")
add_body(doc, "Other limitations are the use of one pretrained YOLO model, one Haar cascade, a fixed confidence threshold, CPU-only timing and a greedy IoU matching rule. The evaluation is also image-level rather than video-level; it does not measure temporal stability, tracking or frame-to-frame identity consistency. Manual ground truth is carefully reviewed but still has annotation uncertainty, especially for partially visible faces.")
add_heading(doc, "10.2. Future Improvements", 2)
add_table(doc, ["Improvement", "Concrete next step"], [
    ["More diverse data", "Add images from different cameras, distances, poses, weather and lighting while preserving the same annotation schema."],
    ["Stratified evaluation", "Report confidence intervals or repeated category-balanced splits when the dataset is large enough."],
    ["Detector tuning", "Run a documented confidence and Haar-parameter sensitivity study without changing the fixed baseline comparison."],
    ["Better localization analysis", "Report IoU distributions and separate near-miss localization errors from complete misses."],
    ["Video extension", "Add tracking and temporal smoothing to evaluate stable people counting across frames."],
], [1.6, 5.2], font_size=8)

add_heading(doc, "11. CONCLUSION", 1)
add_body(doc, "This project provides a controlled comparison of Haar Cascade and YOLOv8n-Face on 23 group images across normal, low-light and challenging conditions. It measures both detection quality and people-counting error rather than relying only on visual inspection. The results support the guiding question's cautious answer: an image that looks clearer does not necessarily produce a higher detection score, and the effect depends on the detector and the image condition.")

add_heading(doc, "11.1. Reproducibility, Ethics and AI Use", 2)
add_body(doc, "The experiment can be reproduced with Python, OpenCV, pandas, NumPy, Ultralytics, matplotlib and python-docx. The dependency list, model card, source code, annotations and generated outputs are included in the project folder. The command is: python src/run_experiment.py --images data/images --annotations data/annotations.csv --output outputs. The fixed confidence and matching thresholds are recorded in this report and in the source code.")
add_body(doc, "The images are intended for coursework and were collected with group consent. No minors, identity labels or face-recognition operations are used. AI assistance was used to help scaffold code, inspect annotations, organize the report and debug the execution environment. The group remains responsible for checking the annotations, results and interpretation and for explaining the complete project during the defense.")

add_heading(doc, "12. GROUP MEMBER CONTRIBUTIONS", 1)
add_table(doc, ["Member", "Primary contribution"], [
    ["221015034", "Dataset organization, image selection, ground-truth review and experiment execution."],
    ["221015053", "Image enhancement methods, manual histogram equalization, Haar setup and metric verification."],
    ["221015014", "YOLOv8n-Face setup, visualizations, report preparation and presentation preparation."],
], [1.4, 5.2])

add_heading(doc, "13. LIBRARIES AND REFERENCES", 1)
add_table(doc, ["Library / source", "Use in the project"], [
    ["OpenCV", "Image reading, colour-space conversion, Haar Cascade and CLAHE."],
    ["NumPy", "Histogram/CDF calculations, LUT generation and Unicode-safe image reading."],
    ["pandas", "Annotation, metric and summary-table management."],
    ["Ultralytics", "CPU inference with the YOLOv8n-Face model."],
    ["matplotlib", "Performance charts and the low-light histogram figure."],
    ["python-docx", "Generating this report with tables, figures and formatting."],
], [1.8, 5.0], font_size=8)
add_heading(doc, "13.1. References", 2)
add_reference(doc, "1. Viola & Jones, CVPR 2001.  2. OpenCV Haar Cascades: github.com/opencv/opencv/tree/4.x/data/haarcascades")
add_reference(doc, "3. Lindevs YOLOv8-Face 1.0.1: github.com/lindevs/yolov8-face  4. Ultralytics documentation: docs.ultralytics.com")
add_reference(doc, "5. Yang et al., WIDER FACE, CVPR 2016.")

add_heading(doc, "14. APPENDIX: REPRODUCIBILITY", 1)
add_body(doc, "The following excerpt represents the core one-to-one matching rule used by evaluation.py. It is included so that the reported TP, FP and FN values can be traced directly to an explicit implementation rather than to an unspecified library default.")
add_code(doc, "candidates = sorted(\n    ((iou(g, p), gi, pi)\n     for gi, g in enumerate(gt)\n     for pi, p in enumerate(pred)),\n    reverse=True)\n\nfor value, gi, pi in candidates:\n    if value >= threshold and gi not in used_g and pi not in used_p:\n        used_g.add(gi)\n        used_p.add(pi)\n        tp += 1")
add_body(doc, "This appendix, the source files, the annotation CSV, the model card and the generated outputs are included in the submission ZIP. Together they provide the material needed to inspect the implementation, rerun the experiment and explain the result during the project presentation.")

doc.core_properties.title = "Face Detection and People Counting under Challenging Imaging Conditions"
doc.core_properties.subject = "Digital Image Processing Project Report"
doc.core_properties.author = "221015034, 221015053, 221015014"
doc.save(OUT)
print(OUT)

