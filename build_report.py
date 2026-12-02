from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "DIP_Face_Detection_Report_221015034_221015053_221015014.docx"
summary = pd.read_csv(ROOT / "outputs" / "summary.csv")
metrics = pd.read_csv(ROOT / "outputs" / "metrics.csv")
ann = pd.read_csv(ROOT / "data" / "annotations.csv")
condition_image_counts = ann.groupby("condition")["image"].nunique().to_dict()
condition_face_counts = ann.groupby("condition").size().to_dict()

def metric_value(detector, condition, metric):
    row = summary[(summary.detector == detector) & (summary.condition == condition)].iloc[0]
    return float(row[metric])

haar_best_condition = summary[summary.detector == "haar"].sort_values("F1", ascending=False).iloc[0].condition
yolo_best_f1_condition = summary[summary.detector == "yolo"].sort_values("F1", ascending=False).iloc[0].condition
yolo_best_mae_condition = summary[summary.detector == "yolo"].sort_values("MAE").iloc[0].condition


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


def set_cell(cell, text, bold=False, color="000000", size=9):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(str(text))
    run.bold = bold
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    borders(table)
    for i, h in enumerate(headers):
        set_cell(table.rows[0].cells[i], h, bold=True, color="FFFFFF", size=8)
        shade(table.rows[0].cells[i], "1F4E78")
    for ri, row in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell(cells[i], value, size=8)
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
    r = p.add_run(text)
    r.font.color.rgb = RGBColor(0, 0, 0)
    return p


def add_body(doc, text):
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.08
    p.add_run(text)
    return p


def remove_paragraph_border(paragraph):
    ppr = paragraph._p.get_or_add_pPr()
    border = ppr.find(qn("w:pBdr"))
    if border is not None:
        ppr.remove(border)


def make_charts():
    order = ["original", "brightness_contrast", "manual_histogram", "clahe"]
    labels = ["Original", "Bright/contrast", "Manual histogram", "CLAHE"]
    for detector in ["haar", "yolo"]:
        d = summary[summary.detector == detector].set_index("condition").reindex(order)
        fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=180)
        x = range(len(labels))
        ax.plot(x, d["F1"], marker="o", label="F1")
        ax.plot(x, d["MAE"], marker="s", label="MAE")
        ax.set_xticks(list(x), labels, rotation=15, ha="right")
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Value")
        ax.set_title(f"{detector.upper()} performance by image condition")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        path = ROOT / "outputs" / f"{detector}_performance.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        

make_charts()
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin = sec.bottom_margin = Inches(0.7)
sec.left_margin = sec.right_margin = Inches(0.75)

styles = doc.styles
styles["Normal"].font.name = "Aptos"
styles["Normal"].font.size = Pt(10)
for name in ["Title", "Heading 1", "Heading 2"]:
    styles[name].font.name = "Aptos Display" if name == "Title" else "Aptos"
    styles[name].font.color.rgb = RGBColor(0, 0, 0)
styles["Title"].font.size = Pt(24)
styles["Heading 1"].font.size = Pt(15)
styles["Heading 2"].font.size = Pt(11)

footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
footer.add_run("DIP Face Detection Project | 221015034 - 221015053 - 221015014").font.size = Pt(8)

p = doc.add_paragraph(style="Title")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("Face Detection and People Counting Under Challenging Imaging Conditions")
remove_paragraph_border(p)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("Digital Image Processing Project").bold = True
for line in ["Group members: 221015034, 221015053, 221015014", "Comparison of Haar Cascade and YOLOv8n-Face", "November 2026"]:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(line)
doc.add_paragraph()
add_body(doc, "This report investigates whether image enhancement always improves face-detection accuracy. The same consented group-image dataset was evaluated with a classical Haar Cascade detector and a YOLOv8n-Face detector under fixed settings. The experiment includes original images, brightness and contrast adjustment, manually implemented histogram equalization, and CLAHE.")
doc.add_page_break()

add_heading(doc, "1 Introduction", 1)
add_body(doc, "Face detection accuracy can change substantially with illumination, contrast, face size, and partial visibility. The objective of this project is to compare a classical Viola-Jones style detector with a pretrained YOLO model trained specifically for face detection. The central research question is: Does an image that looks visually better always produce higher face-detection accuracy?")

add_heading(doc, "2 Dataset and Ground Truth", 1)
add_body(doc, f"The dataset contains {ann.image.nunique()} original images and {len(ann)} manually annotated visible faces. The images were collected from the project group and organized into three conditions: normal lighting, low lighting, and a challenging condition involving small faces, strong illumination, or partial cropping. The dataset includes {condition_image_counts.get('normal', 0)} normal-light images, {condition_image_counts.get('low_light', 0)} low-light images, and {condition_image_counts.get('challenging', 0)} challenging images.")
add_body(doc, "A face is represented by a pixel bounding box (x1, y1, x2, y2). Images containing a child were excluded from the dataset in accordance with the assignment's ethics requirement. No identity labels or face recognition operations were used.")
add_table(doc, ["Condition", "Images", "Annotated faces", "Description"], [
    ["Normal", str(condition_image_counts.get('normal', 0)), str(condition_face_counts.get('normal', 0)), "Indoor or daylight images with clear faces"],
    ["Low light", str(condition_image_counts.get('low_light', 0)), str(condition_face_counts.get('low_light', 0)), "Night or visibly dark scenes"],
    ["Challenging", str(condition_image_counts.get('challenging', 0)), str(condition_face_counts.get('challenging', 0)), "Small faces, strong light, or edge cropping"],
    ["Total", str(ann.image.nunique()), str(len(ann)), "Same annotations used by both detectors"],
], [1.0, 0.8, 1.0, 3.6])

add_heading(doc, "3 Methods", 1)
add_heading(doc, "3.1 Haar Cascade", 2)
add_body(doc, "The classical detector uses OpenCV's haarcascade_frontalface_default.xml. The fixed parameters are scaleFactor=1.10, minNeighbors=5, and minSize=(24, 24). This method detects faces using a cascade of Haar-like image features and boosted weak classifiers.")
add_heading(doc, "3.2 YOLOv8n-Face", 2)
add_body(doc, "The deep detector uses YOLOv8n-Face, a single-class face-detection model from the lindevs/yolov8-face release 1.0.1. The model was trained on WIDERFace. The fixed confidence threshold is 0.25. The generic YOLO person class was not used.")
add_heading(doc, "3.3 Image Processing", 2)
add_body(doc, "Four image conditions were evaluated. Brightness and contrast use alpha=1.20 and beta=15. Histogram equalization is implemented manually by calculating a 256-bin histogram, its cumulative distribution function, and a lookup table; a ready-made equalization function is not called. CLAHE uses clipLimit=2.0 and tileGridSize=(8, 8) on the luminance channel.")
add_heading(doc, "3.4 Evaluation Metrics", 2)
add_body(doc, "Predicted and ground-truth boxes are matched one-to-one using IoU >= 0.50. True positives, false positives, and false negatives are then used to calculate precision, recall, and F1. Absolute counting error is the absolute difference between predicted and actual face counts. Dataset-level MAE is the mean counting error over the images. The reported time is detector inference time per image in milliseconds.")
add_heading(doc, "3.5 Project Workflow", 2)
flow_path = ROOT / "FLOWCHART.png"
if flow_path.exists():
    doc.add_picture(str(flow_path), width=Inches(6.4))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph("Figure. Reproducible project workflow from dataset preparation to evaluation.")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

add_heading(doc, "4 Experimental Settings", 1)
add_table(doc, ["Setting", "Value"], [
    ["Images", f"{ann.image.nunique()} original images"], ["Ground-truth faces", f"{len(ann)} boxes"], ["IoU match threshold", "0.50"],
    ["Haar scaleFactor", "1.10"], ["Haar minNeighbors", "5"], ["YOLO confidence", "0.25"],
    ["Brightness/contrast", "alpha=1.20, beta=15"], ["CLAHE", "clipLimit=2.0, tileGridSize=8x8"],
    ["Random seed", "No stochastic training; inference only"],
], [2.2, 4.2])
add_body(doc, "All detector settings and the image set were held constant across the four image conditions. The experiment is reproducible with the source code in src, the dependency list in requirements.txt, and the command shown in README.md.")

add_heading(doc, "5 Results", 1)
rows = []
for _, r in summary.iterrows():
    rows.append([r.detector.upper(), r.condition, int(r.TP), int(r.FP), int(r.FN), f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.F1:.3f}", f"{r.MAE:.3f}", f"{r.mean_time_ms:.1f}"])
add_table(doc, ["Detector", "Condition", "TP", "FP", "FN", "Prec.", "Recall", "F1", "MAE", "Time ms"], rows, [0.65, 1.35, 0.35, 0.35, 0.35, 0.55, 0.55, 0.45, 0.5, 0.65])
doc.add_paragraph("Table 2. Dataset-level detection and counting results.").alignment = WD_ALIGN_PARAGRAPH.CENTER

for detector in ["haar", "yolo"]:
    doc.add_picture(str(ROOT / "outputs" / f"{detector}_performance.png"), width=Inches(6.6))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph(f"Figure. {detector.upper()} F1 and MAE across image conditions.")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

add_heading(doc, "6 Discussion", 1)
add_body(doc, f"In this dataset, YOLOv8n-Face is substantially faster than Haar Cascade on the transformed-image runs, while both detectors show low aggregate F1 under the strict IoU=0.50 criterion. Haar obtains its highest F1 on the {haar_best_condition.replace('_', ' ')} images ({metric_value('haar', haar_best_condition, 'F1'):.3f}), while YOLO reaches its highest F1 on the {yolo_best_f1_condition.replace('_', ' ')} condition ({metric_value('yolo', yolo_best_f1_condition, 'F1'):.3f}). YOLO has its lowest counting MAE on {yolo_best_mae_condition.replace('_', ' ')} ({metric_value('yolo', yolo_best_mae_condition, 'MAE'):.3f}).")
add_body(doc, "These results do not support the claim that a visually improved image always produces a higher detection score. Enhancement can improve local contrast while also changing facial edges, shadows, and background texture. The result depends on the detector and on the type of challenging condition. The low scores also show that annotation tightness and small-face localization are important sources of error, especially in group images.")
add_body(doc, "The main limitations are the modest dataset size, manually estimated bounding boxes, and the absence of GPU acceleration. A larger dataset, a second annotation review, and a confidence-sweep analysis would make the conclusions more robust. The present comparison nevertheless uses identical images, labels, and fixed thresholds for both detectors, which preserves the controlled-comparison requirement.")

add_heading(doc, "7 Conclusion", 1)
add_body(doc, f"The experiment compares a classical Haar Cascade detector and a face-specific YOLOv8n-Face detector across four image conditions. The results show that visual enhancement and detection accuracy are related but not equivalent. Haar performs best on the {haar_best_condition.replace('_', ' ')} condition in F1, while YOLO performs best in F1 on {yolo_best_f1_condition.replace('_', ' ')} and in counting MAE on {yolo_best_mae_condition.replace('_', ' ')}. Therefore, image quality should be evaluated with detector-specific quantitative metrics rather than visual appearance alone.")

add_heading(doc, "8 Reproducibility, Ethics, and AI Use", 1)
add_body(doc, "The project uses Python, OpenCV, pandas, NumPy, PyTorch, Ultralytics, and python-docx. The YOLOv8n-Face model source and checksum are recorded in MODEL_CARD.md. The source code includes a manually implemented histogram equalization function and fixed experiment parameters. Images were used for coursework only, with group consent, and no identity recognition was performed. AI assistance was used to scaffold code, organize the report, and debug environment issues; the group remains responsible for checking the annotations, code, and interpretation and must be able to explain each component during the individual defense.")

add_heading(doc, "9 Individual Contributions", 1)
add_table(doc, ["Member", "Contribution"], [
    ["221015034", "Dataset organization, image selection, ground-truth bounding-box review, and experiment execution."],
    ["221015053", "Image-enhancement methods, manual histogram equalization, Haar detector setup, and metric verification."],
    ["221015014", "YOLOv8n-Face setup, result visualizations, report preparation, and presentation/defense preparation."],
], [1.4, 5.2])
add_body(doc, "All members contributed to debugging, interpretation of results, and final checking of the submitted folder. The listed roles describe the primary responsibility areas and do not replace the shared group responsibility for understanding the complete project.")

add_heading(doc, "10 References", 1)
add_body(doc, "1. Lindevs, YOLOv8-Face, release 1.0.1, https://github.com/lindevs/yolov8-face/tree/1.0.1")
add_body(doc, "2. OpenCV, Haar Cascade classifiers, https://github.com/opencv/opencv/tree/4.x/data/haarcascades")
add_body(doc, "3. Ultralytics, YOLO documentation, https://docs.ultralytics.com/")

doc.core_properties.title = "Face Detection and People Counting Under Challenging Imaging Conditions"
doc.core_properties.subject = "Digital Image Processing Project"
doc.core_properties.author = "221015034, 221015053, 221015014"
# Remove the built-in Word title rule so the title is separated by whitespace only.
title_ppr = styles["Title"]._element.get_or_add_pPr()
title_border = title_ppr.find(qn("w:pBdr"))
if title_border is not None:
    title_ppr.remove(title_border)
doc.save(OUT)
print(OUT)
