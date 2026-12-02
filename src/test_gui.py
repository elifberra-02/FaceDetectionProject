"""Presentation interface for the face-detection project.

Layout mirrors the course mock-up: source -> preprocessing -> detection, four
image panels (original / preprocessed / YOLO / Viola-Jones) and a result bar.
All UI labels stay in English. Both detectors always run on the same image so
their boxes, counts and timings can be compared in a single click.
"""
import queue
import threading
import time
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk

from image_processing import brightness_contrast, clahe, manual_histogram_equalization
from gui_support import ROOT, discover_images, import_photos, import_zip

BG = "#EEF2F7"
CARD = "white"
BORDER = "#DCE3EC"
INK = "#12243D"
MUTED = "#5B6B80"
BLUE = "#2563EB"
BLUE_DARK = "#1D4ED8"
GREEN = "#16A34A"
GREEN_DARK = "#15803D"
RED = "#DC2626"
PURPLE = "#7C3AED"
SOFT = "#F5F8FC"
YOLO_COLOR = (0, 0, 255)      # red boxes (BGR)
VIOLA_COLOR = (0, 170, 40)    # green boxes (BGR)


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
def read_image_unicode(path):
    """Read Windows paths that contain Turkish characters reliably."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def bgr_to_pil(image):
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def haar_detect(gray, cascade):
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in boxes]


def yolo_detect(image, model):
    result = model.predict(image, conf=0.25, verbose=False)[0]
    boxes, confidences = [], []
    for box in result.boxes:
        boxes.append(tuple(int(value) for value in box.xyxy[0].tolist()))
        confidences.append(float(box.conf[0]))
    return boxes, confidences


def draw_boxes(image, boxes, color, labels=None):
    canvas = image.copy()
    thickness = max(2, int(round(min(image.shape[:2]) / 400)))
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        if labels:
            text = labels[index]
            (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, max(1, thickness - 1))
            cv2.rectangle(canvas, (x1, max(0, y1 - text_h - 7)), (x1 + text_w + 8, y1), color, -1)
            cv2.putText(canvas, text, (x1 + 4, max(text_h, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), max(1, thickness - 1), cv2.LINE_AA)
    return canvas


class Models:
    """Lazy, thread-safe access to the Haar cascade and the YOLO face model."""

    def __init__(self, root):
        self.root = root
        self._lock = threading.Lock()
        self._cascade = None
        self._yolo = None

    def cascade(self):
        if self._cascade is None:
            path = self.root / "models" / "haarcascade_frontalface_default.xml"
            if not path.is_file():
                path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(str(path))
            if cascade.empty():
                raise RuntimeError("The Haar cascade could not be loaded.")
            self._cascade = cascade
        return self._cascade

    def yolo(self):
        with self._lock:
            if self._yolo is None:
                from ultralytics import YOLO
                weights = self.root / "models" / "yolov8n-face.pt"
                if not weights.is_file():
                    raise FileNotFoundError(f"YOLO weights not found: {weights}")
                model = YOLO(str(weights))
                model.predict(np.zeros((320, 320, 3), dtype=np.uint8), conf=0.25, verbose=False)
                self._yolo = model
            return self._yolo


# --------------------------------------------------------------------------- #
# Widgets
# --------------------------------------------------------------------------- #
class ImagePanel(tk.Frame):
    def __init__(self, parent, title, accent, show_count=False):
        super().__init__(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        self._source = None
        self._photo = None
        self.placeholder = "No image selected"
        header = tk.Frame(self, bg=CARD)
        header.pack(fill="x", padx=16, pady=(12, 8))
        tk.Label(header, text=title, bg=CARD, fg=accent,
                 font=("Segoe UI", 11, "bold")).pack(side="left")
        self.count = None
        if show_count:
            self.count = tk.Label(header, text="— faces", bg=CARD, fg=INK, font=("Segoe UI", 10, "bold"))
            self.count.pack(side="right")
        self.canvas = tk.Canvas(self, bg="#E9EFF6", highlightthickness=0, height=300)
        self.canvas.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.canvas.configure(cursor="hand2")
        self.canvas.bind("<Configure>", lambda _event: self._render())
        self.canvas.bind("<Button-1>", self._enlarge)
        self._render()

    def set_image(self, image, count=None):
        self._source = image
        if self.count is not None:
            self.count.configure(text="— faces" if count is None
                                 else f"{count} {'face' if count == 1 else 'faces'}")
        self._render()

    def clear(self, placeholder="No image selected"):
        self._source = None
        self.placeholder = placeholder
        if self.count is not None:
            self.count.configure(text="— faces")
        self._render()

    def _render(self):
        self.canvas.delete("all")
        width, height = max(10, self.canvas.winfo_width()), max(10, self.canvas.winfo_height())
        if self._source is None:
            self.canvas.create_text(width / 2, height / 2, text=self.placeholder, fill=MUTED,
                                    font=("Segoe UI", 10), width=max(80, width - 30), justify="center")
            return
        fitted = ImageOps.contain(self._source, (max(1, width - 16), max(1, height - 16)),
                                  Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(fitted)
        self.canvas.create_image(width / 2, height / 2, image=self._photo)

    def _enlarge(self, _event=None):
        if self._source is None:
            return
        window = tk.Toplevel(self)
        window.title("Captured view")
        window.geometry("1000x720")
        window.configure(bg=CARD)
        canvas = tk.Canvas(window, bg="#E9EFF6", highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        state = {}

        def render(_event=None):
            width, height = max(10, canvas.winfo_width()), max(10, canvas.winfo_height())
            fitted = ImageOps.contain(self._source, (max(1, width - 10), max(1, height - 10)),
                                      Image.Resampling.LANCZOS)
            state["photo"] = ImageTk.PhotoImage(fitted)
            canvas.delete("all")
            canvas.create_image(width / 2, height / 2, image=state["photo"])

        canvas.bind("<Configure>", render)
        window.bind("<Escape>", lambda _event: window.destroy())


# --------------------------------------------------------------------------- #
# Main application
# --------------------------------------------------------------------------- #
class FaceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Digital Image Processing - Face Detection Project")
        width = min(1560, self.root.winfo_screenwidth() - 60)
        height = min(900, self.root.winfo_screenheight() - 80)
        self.root.geometry(f"{width}x{height}+20+20")
        self.root.minsize(min(1180, width), min(760, height))
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.report_callback_exception = self._unexpected

        self.models = Models(ROOT)
        self.events = queue.Queue()
        self.busy = False
        self.original_bgr = None
        self.files = []
        self.folder = ROOT / "data" / "test_images"
        self.last_counts = {"yolo": None, "viola": None}
        self._preview_after = None
        self._initializing = True

        self.source_mode = tk.StringVar(value="file")
        self.var_hist = tk.BooleanVar(value=False)
        self.var_clahe = tk.BooleanVar(value=False)
        self.var_brightness = tk.DoubleVar(value=10)
        self.var_contrast = tk.DoubleVar(value=1.3)
        self.var_method = tk.StringVar(value="yolo")
        self.value_brightness = tk.StringVar(value="10")
        self.value_contrast = tk.StringVar(value="1.30")
        self.value_count = tk.StringVar(value="—")
        self.value_yolo_time = tk.StringVar(value="—")
        self.value_viola_time = tk.StringVar(value="—")
        self.photo_choice = tk.StringVar()
        self.source_label = tk.StringVar(value="No source selected")
        self.camera_index = tk.StringVar(value="0")

        self._build()
        self._initializing = False

        self.root.after(60, self._drain)
        threading.Thread(target=self._preload, daemon=True).start()

    # ----- layout ---------------------------------------------------------- #
    def _step_card(self, parent, number, title, color):
        card = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        head = tk.Frame(card, bg=CARD)
        head.pack(fill="x", padx=16, pady=(14, 10))
        badge = tk.Canvas(head, width=28, height=28, bg=CARD, highlightthickness=0)
        badge.create_oval(2, 2, 26, 26, fill=color, outline="")
        badge.create_text(14, 14, text=str(number), fill="white", font=("Segoe UI", 11, "bold"))
        badge.pack(side="left")
        tk.Label(head, text=title, bg=CARD, fg=INK, font=("Segoe UI", 12, "bold")).pack(side="left", padx=(10, 0))
        body = tk.Frame(card, bg=CARD)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        return card, body

    def _primary_button(self, parent, text, command, color=BLUE, dark=None, pady=9):
        return tk.Button(parent, text=text, command=command, cursor="hand2", relief="flat", bd=0,
                         bg=color, fg="white", activebackground=dark or color,
                         activeforeground="white", disabledforeground="#C7D2E2",
                         font=("Segoe UI", 11, "bold"), padx=14, pady=pady, highlightthickness=0)

    def _secondary_button(self, parent, text, command):
        return tk.Button(parent, text=text, command=command, cursor="hand2", relief="flat", bd=0,
                         bg="#E7EEF7", fg=INK, activebackground="#D8E3F1", activeforeground=INK,
                         disabledforeground="#9AA8BC", font=("Segoe UI", 10),
                         padx=10, pady=7, highlightthickness=0)

    def _value_box(self, parent, textvariable, width=6):
        return tk.Label(parent, textvariable=textvariable, bg="white", fg=INK, relief="solid", bd=1,
                        width=width, anchor="center", font=("Segoe UI", 10, "bold"))

    def _build(self):
        header = tk.Frame(self.root, bg="white", highlightbackground=BORDER, highlightthickness=1)
        header.pack(fill="x")
        tk.Label(header, text="Digital Image Processing - Face Detection Project", bg="white", fg=INK,
                 font=("Segoe UI", 14, "bold")).pack(side="left", padx=22, pady=14)
        tk.Label(header, text="Haar Cascade + YOLOv8n-Face · fixed thresholds", bg="white", fg=MUTED,
                 font=("Segoe UI", 10)).pack(side="right", padx=22)

        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True, padx=20, pady=16)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=1)

        # --- Step cards ---
        steps = tk.Frame(main, bg=BG)
        steps.grid(row=0, column=0, sticky="ew")
        for index in range(3):
            steps.columnconfigure(index, weight=1, uniform="steps")

        card1, body1 = self._step_card(steps, 1, "Image source", BLUE)
        card1.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        card2, body2 = self._step_card(steps, 2, "Preprocessing", GREEN)
        card2.grid(row=0, column=1, sticky="nsew", padx=7)
        card3, body3 = self._step_card(steps, 3, "Detection", RED)
        card3.grid(row=0, column=2, sticky="nsew", padx=(7, 0))

        self._build_source(body1)
        self._build_preprocessing(body2)
        self._build_detection(body3)

        # --- Image panels ---
        images = tk.Frame(main, bg=BG)
        images.grid(row=1, column=0, sticky="nsew", pady=(14, 12))
        images.rowconfigure(0, weight=1)
        for index in range(4):
            images.columnconfigure(index, weight=1, uniform="imgs")
        self.panel_original = ImagePanel(images, "Original image", BLUE)
        self.panel_processed = ImagePanel(images, "Preprocessed result", PURPLE)
        self.panel_yolo = ImagePanel(images, "YOLO result", RED, show_count=True)
        self.panel_viola = ImagePanel(images, "Viola-Jones result", GREEN, show_count=True)
        for index, panel in enumerate((self.panel_original, self.panel_processed,
                                       self.panel_yolo, self.panel_viola)):
            panel.grid(row=0, column=index, sticky="nsew",
                       padx=(0 if index == 0 else 5, 0 if index == 3 else 5))

        # --- Result bar ---
        results = tk.Frame(main, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        results.grid(row=2, column=0, sticky="ew")
        inner = tk.Frame(results, bg=CARD)
        inner.pack(fill="x", padx=18, pady=14)
        inner.columnconfigure(3, weight=1)

        self._info_block(inner, 0, "Face count", self.value_count, BLUE)
        self._divider(inner, 1)
        self._info_block(inner, 2, "YOLO time", self.value_yolo_time, INK)
        self._divider(inner, 3, spacer=True)
        self._info_block(inner, 4, "Viola-Jones time", self.value_viola_time, INK)

        self.banner = tk.Frame(inner, bg="#E7F6EC", highlightbackground="#BFE6CD", highlightthickness=1)
        self.banner.grid(row=0, column=5, sticky="e")
        self.banner_text = tk.Label(self.banner, text="Ready to detect.", bg="#E7F6EC", fg=GREEN_DARK,
                                    font=("Segoe UI", 11, "bold"), padx=16, pady=12)
        self.banner_text.pack()

        # Populate the default test folder lazily.
        self.root.after(50, self._use_default_folder)

    def _build_source(self, body):
        for text, value in (("Camera", "camera"), ("From file", "file")):
            tk.Radiobutton(body, text=text, variable=self.source_mode, value=value,
                           command=self._on_mode_changed, bg=CARD, activebackground=CARD, fg=INK,
                           selectcolor=CARD, font=("Segoe UI", 10), highlightthickness=0,
                           anchor="w").pack(fill="x")

        self.camera_frame = tk.Frame(body, bg=CARD)
        row = tk.Frame(self.camera_frame, bg=CARD)
        row.pack(fill="x", pady=(8, 0))
        tk.Label(row, text="Camera", bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(side="left")
        ttk.Spinbox(row, from_=0, to=9, width=3, textvariable=self.camera_index,
                    font=("Segoe UI", 10)).pack(side="left", padx=(6, 8))
        self.connect_button = self._primary_button(row, "Connect camera", self._connect_camera, BLUE, BLUE_DARK)
        self.connect_button.pack(side="left", fill="x", expand=True)

        self.file_frame = tk.Frame(body, bg=CARD)
        self.select_button = self._primary_button(self.file_frame, "Select photos", self._choose_photos, BLUE, BLUE_DARK)
        self.select_button.pack(fill="x", pady=(8, 6))
        row = tk.Frame(self.file_frame, bg=CARD)
        row.pack(fill="x")
        self.folder_button = self._secondary_button(row, "Open folder", self._choose_folder)
        self.folder_button.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.zip_button = self._secondary_button(row, "Open ZIP", self._choose_zip)
        self.zip_button.pack(side="left", fill="x", expand=True, padx=(4, 0))

        picker = tk.Frame(self.file_frame, bg=CARD)
        picker.pack(fill="x", pady=(8, 0))
        self.photo_selector = ttk.Combobox(picker, textvariable=self.photo_choice, state="readonly",
                                           font=("Segoe UI", 9), width=10)
        self.photo_selector.pack(side="left", fill="x", expand=True)
        self.photo_selector.bind("<<ComboboxSelected>>", lambda _event: self._load_selected())
        for text, offset in (("◀", -1), ("▶", 1)):
            tk.Button(picker, text=text, command=lambda step=offset: self._next_photo(step),
                      relief="flat", bd=0, bg="#E7EEF7", fg=INK, activebackground="#D8E3F1",
                      font=("Segoe UI", 9), padx=7, pady=3, cursor="hand2").pack(side="left", padx=(4, 0))

        tk.Label(body, textvariable=self.source_label, bg=CARD, fg=MUTED,
                 font=("Segoe UI", 9), wraplength=300, justify="left").pack(fill="x", pady=(8, 0))

        self.camera_frame.pack(fill="x")
        self.file_frame.pack(fill="x")
        self._on_mode_changed()

    def _build_preprocessing(self, body):
        tk.Checkbutton(body, text="Histogram equalization", variable=self.var_hist,
                       command=self._on_settings, bg=CARD, activebackground=CARD, fg=INK,
                       selectcolor=CARD, font=("Segoe UI", 10), highlightthickness=0,
                       anchor="w").pack(fill="x")
        tk.Checkbutton(body, text="Adaptive histogram equalization (CLAHE)", variable=self.var_clahe,
                       command=self._on_settings, bg=CARD, activebackground=CARD, fg=INK,
                       selectcolor=CARD, font=("Segoe UI", 10), highlightthickness=0,
                       anchor="w").pack(fill="x", pady=(2, 8))

        brightness_row = tk.Frame(body, bg=CARD)
        brightness_row.pack(fill="x", pady=(2, 0))
        tk.Label(brightness_row, text="Brightness", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 10)).grid(row=0, column=0, sticky="w")
        tk.Scale(brightness_row, variable=self.var_brightness, from_=-100, to=100, resolution=1,
                 orient="horizontal", showvalue=False, bg=CARD, troughcolor="#DCE3EC",
                 activebackground=BLUE, highlightthickness=0, bd=0, width=10, sliderlength=18,
                 command=self._brightness_changed).grid(row=0, column=1, sticky="ew", padx=(10, 8), pady=2)
        self._value_box(brightness_row, self.value_brightness).grid(row=0, column=2)
        brightness_row.columnconfigure(1, weight=1)

        contrast_row = tk.Frame(body, bg=CARD)
        contrast_row.pack(fill="x", pady=(4, 0))
        tk.Label(contrast_row, text="Contrast", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 10)).grid(row=0, column=0, sticky="w")
        tk.Scale(contrast_row, variable=self.var_contrast, from_=0.5, to=2.0, resolution=0.05,
                 orient="horizontal", showvalue=False, bg=CARD, troughcolor="#DCE3EC",
                 activebackground=BLUE, highlightthickness=0, bd=0, width=10, sliderlength=18,
                 command=self._contrast_changed).grid(row=0, column=1, sticky="ew", padx=(10, 8), pady=2)
        self._value_box(contrast_row, self.value_contrast).grid(row=0, column=2)
        contrast_row.columnconfigure(1, weight=1)

    def _build_detection(self, body):
        tk.Label(body, text="Detection method", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 10)).pack(anchor="w")
        methods = tk.Frame(body, bg=CARD)
        methods.pack(fill="x", pady=(2, 0))
        for text, value in (("YOLO", "yolo"), ("Viola-Jones", "viola")):
            tk.Radiobutton(methods, text=text, variable=self.var_method, value=value,
                           command=self._update_headline, bg=CARD, activebackground=CARD, fg=INK,
                           selectcolor=CARD, font=("Segoe UI", 10), highlightthickness=0,
                           anchor="w").pack(side="left", padx=(0, 14))
        self.detect_button = self._primary_button(body, "Detect", self._detect, GREEN, GREEN_DARK, pady=11)
        self.detect_button.pack(fill="x", pady=(12, 0))
        tk.Label(body, text="Both detectors run on the same image.", bg=CARD, fg=MUTED,
                 font=("Segoe UI", 9)).pack(anchor="w", pady=(8, 0))

    def _info_block(self, parent, column, title, variable, color):
        block = tk.Frame(parent, bg=CARD)
        block.grid(row=0, column=column, sticky="w", padx=(0, 18))
        tk.Label(block, text=title, bg=CARD, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w")
        tk.Label(block, textvariable=variable, bg=CARD, fg=color,
                 font=("Segoe UI", 18, "bold")).pack(anchor="w")

    def _divider(self, parent, column, spacer=False):
        if spacer:
            tk.Frame(parent, bg=CARD, width=8).grid(row=0, column=column)
            return
        tk.Frame(parent, bg=BORDER, width=1).grid(row=0, column=column, sticky="ns", padx=(0, 18), pady=4)

    # ----- source handling ------------------------------------------------- #
    def _on_mode_changed(self):
        if self.source_mode.get() == "camera":
            self.file_frame.pack_forget()
            self.camera_frame.pack(fill="x")
        else:
            self.camera_frame.pack_forget()
            self.file_frame.pack(fill="x")

    def _use_default_folder(self):
        try:
            if self.folder.is_dir() and discover_images(self.folder):
                self._load_folder(self.folder)
        except (OSError, ValueError):
            pass

    def _choose_photos(self):
        selected = filedialog.askopenfilenames(
            parent=self.root, title="Select test photos",
            filetypes=[("Photos", "*.jpg *.jpeg *.jfif *.png *.bmp *.webp *.tif *.tiff"),
                       ("All files", "*.*")])
        if not selected:
            return
        try:
            self._load_folder(import_photos([Path(path) for path in selected]),
                              label="Selected photos")
        except (OSError, ValueError) as error:
            messagebox.showerror("Cannot add photos", str(error), parent=self.root)

    def _choose_folder(self):
        selected = filedialog.askdirectory(parent=self.root, title="Choose the photo folder",
                                           initialdir=self.folder)
        if selected:
            self._load_folder(Path(selected))

    def _choose_zip(self):
        selected = filedialog.askopenfilename(parent=self.root, title="Select a test ZIP file",
                                              filetypes=[("ZIP archive", "*.zip")])
        if not selected:
            return
        try:
            self._load_folder(import_zip(Path(selected)), label="Photos from ZIP")
        except (OSError, ValueError) as error:
            messagebox.showerror("Cannot open ZIP", str(error), parent=self.root)

    def _load_folder(self, folder, label=None):
        try:
            files = discover_images(folder)
        except (OSError, ValueError) as error:
            messagebox.showerror("Cannot open folder", str(error), parent=self.root)
            return
        self.folder, self.files = Path(folder), files
        self.photo_selector.configure(values=[path.relative_to(self.folder).as_posix() for path in files])
        if files:
            self.photo_selector.current(0)
        else:
            self.photo_choice.set("")
        self.source_mode.set("file")
        self._on_mode_changed()
        try:
            shown = self.folder.relative_to(ROOT).as_posix()
        except ValueError:
            shown = str(self.folder)
        self.source_label.set(f"{label or 'Folder'}: {shown} · {len(files)} "
                              f"{'photo' if len(files) == 1 else 'photos'}")
        if files:
            self._load_selected()
        else:
            self.original_bgr = None
            self.panel_original.clear("Select photos, a folder or a ZIP")
            self.panel_processed.clear("No image selected")
            self._clear_results("No image selected")

    def _next_photo(self, offset):
        if self.files:
            self.photo_selector.current((max(0, self.photo_selector.current()) + offset) % len(self.files))
            self._load_selected()

    def _load_selected(self):
        index = self.photo_selector.current()
        if index < 0 or index >= len(self.files):
            return
        path = self.files[index]
        image = read_image_unicode(path)
        if image is None:
            messagebox.showerror("Cannot open photo", f"This photo could not be opened:\n{path.name}",
                                 parent=self.root)
            return
        self.original_bgr = image
        self.panel_original.set_image(bgr_to_pil(image))
        self._clear_results("Run Detect to see results")
        self._refresh_preview()

    # ----- enhancement ----------------------------------------------------- #
    def _brightness_changed(self, value):
        self.value_brightness.set(f"{float(value):.0f}")
        self._on_settings()

    def _contrast_changed(self, value):
        self.value_contrast.set(f"{float(value):.2f}")
        self._on_settings()

    def _on_settings(self, _event=None):
        if self._initializing:
            return
        if self._preview_after is not None:
            self.root.after_cancel(self._preview_after)
        self._preview_after = self.root.after(120, self._apply_settings_now)

    def _apply_settings_now(self):
        self._preview_after = None
        self._refresh_preview()
        if self.last_counts["yolo"] is not None or self.last_counts["viola"] is not None:
            self._clear_results("Settings changed - run Detect again")

    def _processing_snapshot(self):
        return {
            "brightness": float(self.var_brightness.get()),
            "contrast": float(self.var_contrast.get()),
            "hist": bool(self.var_hist.get()),
            "clahe": bool(self.var_clahe.get()),
        }

    @staticmethod
    def _apply_processing(image, settings):
        result = brightness_contrast(image, alpha=settings["contrast"], beta=settings["brightness"])
        if settings["hist"]:
            result = manual_histogram_equalization(result)
        if settings["clahe"]:
            result = clahe(result, clip_limit=2.0)
        return result

    def _refresh_preview(self):
        if self.original_bgr is None:
            self.panel_processed.clear("No image selected")
            return
        processed = self._apply_processing(self.original_bgr, self._processing_snapshot())
        self.panel_processed.set_image(bgr_to_pil(processed))

    # ----- camera ---------------------------------------------------------- #
    def _connect_camera(self):
        if self.busy:
            return
        try:
            index = int(self.camera_index.get())
            if not 0 <= index <= 9:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid camera", "Choose a camera number from 0 to 9.",
                                 parent=self.root)
            return
        self._set_busy(True)
        self._set_banner("Connecting camera...", "#E1ECFA", BLUE_DARK)
        threading.Thread(target=self._camera_worker, args=(index,), daemon=True).start()

    def _camera_worker(self, index):
        capture = None
        try:
            capture = cv2.VideoCapture(index)
            if not capture.isOpened():
                self.events.put(("error", f"Camera {index} could not be opened.", ""))
                return
            frame = None
            for _ in range(6):
                ok, candidate = capture.read()
                if ok and candidate is not None:
                    frame = candidate
            if frame is None:
                self.events.put(("error", f"Camera {index} did not return an image.", ""))
                return
            self.events.put(("camera_frame", frame))
        except Exception as error:  # noqa: BLE001 - surfaced to the user
            self.events.put(("error", str(error), traceback.format_exc()))
        finally:
            if capture is not None:
                capture.release()

    # ----- detection ------------------------------------------------------- #
    def _detect(self):
        if self.busy:
            return
        if self.original_bgr is None:
            messagebox.showinfo("No image", "Connect the camera or select a photo first.",
                                parent=self.root)
            return
        settings = self._processing_snapshot()
        image = self.original_bgr.copy()
        self._set_busy(True)
        self._set_banner("Detecting... (first YOLO run can take a few seconds)", "#E1ECFA", BLUE_DARK)
        threading.Thread(target=self._detect_worker, args=(image, settings), daemon=True).start()

    def _detect_worker(self, image, settings):
        try:
            processed = self._apply_processing(image, settings)
            cascade = self.models.cascade()
            start = time.perf_counter()
            viola_boxes = haar_detect(cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY), cascade)
            viola_ms = (time.perf_counter() - start) * 1000
            model = self.models.yolo()
            start = time.perf_counter()
            yolo_boxes, yolo_conf = yolo_detect(processed, model)
            yolo_ms = (time.perf_counter() - start) * 1000
            self.events.put(("detected", processed, viola_boxes, yolo_boxes, yolo_conf, viola_ms, yolo_ms))
        except Exception as error:  # noqa: BLE001 - surfaced to the user
            self.events.put(("error", str(error), traceback.format_exc()))

    def _on_detected(self, processed, viola_boxes, yolo_boxes, yolo_conf, viola_ms, yolo_ms):
        self.panel_processed.set_image(bgr_to_pil(processed))
        yolo_canvas = draw_boxes(processed, yolo_boxes, YOLO_COLOR,
                                 [f"face {confidence:.2f}" for confidence in yolo_conf])
        viola_canvas = draw_boxes(processed, viola_boxes, VIOLA_COLOR, ["face"] * len(viola_boxes))
        self.panel_yolo.set_image(bgr_to_pil(yolo_canvas), len(yolo_boxes))
        self.panel_viola.set_image(bgr_to_pil(viola_canvas), len(viola_boxes))
        self.last_counts = {"yolo": len(yolo_boxes), "viola": len(viola_boxes)}
        self.value_yolo_time.set(f"{yolo_ms / 1000:.3f} s")
        self.value_viola_time.set(f"{viola_ms / 1000:.3f} s")
        self._update_headline()
        self._set_busy(False)

    def _update_headline(self):
        method = self.var_method.get()
        count = self.last_counts.get(method)
        if count is None:
            return
        self.value_count.set(str(count))
        face_word = "face" if count == 1 else "faces"
        self._set_banner(f"Detection completed! {count} {face_word} detected.", "#E7F6EC", GREEN_DARK)

    def _clear_results(self, message="Run Detect to see results"):
        self.last_counts = {"yolo": None, "viola": None}
        self.value_count.set("—")
        self.value_yolo_time.set("—")
        self.value_viola_time.set("—")
        self.panel_yolo.clear(message)
        self.panel_viola.clear(message)
        self._set_banner("Ready to detect.", "#E7F6EC", GREEN_DARK)

    def _set_banner(self, text, background, foreground):
        self.banner.configure(bg=background, highlightbackground=background)
        self.banner_text.configure(text=text, bg=background, fg=foreground)

    def _set_busy(self, busy):
        self.busy = busy
        state = "disabled" if busy else "normal"
        for button in (self.detect_button, self.connect_button, self.select_button,
                       self.folder_button, self.zip_button):
            button.configure(state=state)

    # ----- background plumbing -------------------------------------------- #
    def _preload(self):
        try:
            self.models.cascade()
            self.models.yolo()
            self.events.put(("models_ready",))
        except Exception:  # noqa: BLE001 - detection will report the real error
            self.events.put(("models_error",))

    def _drain(self):
        try:
            while True:
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "camera_frame":
                    self._on_camera_frame(event[1])
                elif kind == "detected":
                    self._on_detected(*event[1:])
                elif kind == "error":
                    self._set_busy(False)
                    self._set_banner("Detection failed.", "#FBEAE7", "#9A4238")
                    messagebox.showerror("Something went wrong", event[1], parent=self.root)
                elif kind == "models_ready":
                    if not self.busy and self.last_counts["yolo"] is None:
                        self._set_banner("Models ready.", "#E7F6EC", GREEN_DARK)
        except queue.Empty:
            pass
        except Exception:
            self._unexpected(*__import__("sys").exc_info())
        finally:
            self.root.after(60, self._drain)

    def _on_camera_frame(self, frame):
        self.original_bgr = frame
        self.panel_original.set_image(bgr_to_pil(frame))
        self.source_label.set(f"Camera {self.camera_index.get()} · single frame captured")
        self._clear_results("Run Detect to see results")
        self._refresh_preview()
        self._set_busy(False)
        self._set_banner("Camera frame captured. Press Detect.", "#E7F6EC", GREEN_DARK)

    def _unexpected(self, exception_type, value, tb):
        details = "".join(traceback.format_exception(exception_type, value, tb))
        try:
            log = ROOT / "outputs" / "gui-error.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(details + "\n")
        except OSError:
            pass
        messagebox.showerror("Interface error", str(value), parent=self.root)

    def _close(self):
        self.root.destroy()


def main():
    root = tk.Tk()
    FaceApp(root)
    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log = ROOT / "outputs" / "gui-error.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(traceback.format_exc(), encoding="utf-8")
        try:
            messagebox.showerror("Cannot open the interface",
                                 f"Error details were saved to:\n{log}")
        except tk.TclError:
            pass
        raise
