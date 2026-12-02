"""Immutable result snapshots and timing labels for the image viewer."""
from functools import lru_cache
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def format_detection_time(elapsed_ms):
    if elapsed_ms is None:
        return "Detection time: —"
    elapsed_ms = float(elapsed_ms)
    if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
        raise ValueError("Detection time must be a finite non-negative number.")
    seconds = elapsed_ms / 1000
    value = "<0.001" if 0 < seconds < 0.001 else f"{seconds:.3f}"
    return f"Detection time: {value} s"


@lru_cache(maxsize=16)
def _font(size):
    for filename in ("segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(filename, size=size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def capture_snapshot(display_image, result_path=None):
    """Prefer the annotated result even when its boxes are hidden in the UI."""
    if result_path is not None:
        with Image.open(Path(result_path)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    return display_image.copy().convert("RGB")


def with_detection_banner(image, method, face_count, elapsed_ms):
    """Append metadata without covering faces or changing the source image."""
    source = image.convert("RGB")
    if elapsed_ms is None:
        return source.copy()
    timing = format_detection_time(elapsed_ms)
    size = max(12, min(96, source.width // 35))
    font = _font(size)
    padding = max(8, size // 2)
    first_line = f"{method} | {face_count} {'face' if face_count == 1 else 'faces'}"
    while size > 8 and max(font.getlength(first_line), font.getlength(timing)) > max(1, source.width - padding * 2):
        size -= 1
        font = _font(size)
    line_height = size + max(4, size // 4)
    banner_height = padding * 2 + line_height * 2
    result = Image.new("RGB", (source.width, source.height + banner_height), "#14233B")
    result.paste(source, (0, 0))
    draw = ImageDraw.Draw(result)
    draw.text((padding, source.height + padding), first_line, font=font, fill="#E5EDF7")
    draw.text((padding, source.height + padding + line_height), timing, font=font, fill="#78E1CA")
    return result
