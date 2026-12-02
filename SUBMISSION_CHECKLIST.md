# Submission Package Checklist

Project: Face Detection and People Counting under Challenging Imaging Conditions  
Group members: 221015034, 221015053, 221015014

- [x] One ZIP archive named `Face_Detection_Project_221015034_221015053_221015014.zip`
- [x] Expanded Word report: `Project_Report_Expanded.docx`
- [x] Source code under `src/`
- [x] Requirements under `requirements.txt`
- [x] Current images under `data/images/`
- [x] Ground-truth annotations under `data/annotations.csv`
- [x] Haar and YOLO model files under `models/`
- [x] Flowchart source and rendered image: `FLOWCHART.mmd`, `FLOWCHART.png`
- [x] Current experiment results under `outputs/`
- [x] Selected low-light histogram analysis under `outputs/image_copy_2_histogram_analysis.png`
- [x] Reproducible histogram script under `tools/create_histogram_figure.py`
- [x] Reproducibility and model information: `README.md`, `MODEL_CARD.md`

Current dataset summary:

- 23 images total
- 87 ground-truth face boxes
- 8 normal images, 8 low-light images, 7 challenging images
- 184 detector-condition experiment records

Run command:

```bash
python src/run_experiment.py --images data/images --annotations data/annotations.csv --output outputs
```

