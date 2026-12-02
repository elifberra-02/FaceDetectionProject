import cv2
import numpy as np


def brightness_contrast(image: np.ndarray, alpha: float = 1.20, beta: int = 15) -> np.ndarray:
    """Apply fixed contrast (alpha) and brightness (beta)."""
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def manual_histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Equalize luminance with a manually computed CDF; no ready-made equalizer."""
    if len(image.shape) == 2:
        y = image
        channels = None
    else:
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
        channels = ycrcb
    hist = np.bincount(y.ravel(), minlength=256).astype(np.float64)
    cdf = hist.cumsum()
    nonzero = np.flatnonzero(hist)
    if nonzero.size == 0 or cdf[nonzero[-1]] == cdf[nonzero[0]]:
        return image.copy()
    cdf_min = cdf[nonzero[0]]
    lut = np.round((cdf - cdf_min) * 255.0 / (cdf[-1] - cdf_min))
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    if channels is None:
        return lut[y]
    channels[:, :, 0] = lut[y]
    return cv2.cvtColor(channels, cv2.COLOR_YCrCb2BGR)


def clahe(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    enhanced = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((enhanced, a, b)), cv2.COLOR_LAB2BGR)
