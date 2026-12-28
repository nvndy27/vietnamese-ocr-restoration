"""Synthetic damage. Every function takes and returns an RGB uint8 image."""
import cv2
import numpy as np

# name -> (family, level). Levels are in pixels for text of 26-32 px.
CONDITIONS = {
    "noise_25": ("noise", 25), "noise_50": ("noise", 50), "noise_75": ("noise", 75),
    "motion_5": ("motion", 5), "motion_9": ("motion", 9), "motion_13": ("motion", 13),
    "defocus_3": ("defocus", 3), "defocus_4": ("defocus", 4), "defocus_5": ("defocus", 5),
}


def noise(img, sigma, rng):
    out = img.astype(np.float32) + rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def motion_kernel(length, angle):
    """Straight-line camera shake, `length` px long at `angle` degrees."""
    size = length + 4 | 1
    big = np.zeros((size * 8, size * 8), np.float32)
    c, r = size * 4, length * 4
    dx, dy = np.cos(np.radians(angle)) * r, np.sin(np.radians(angle)) * r
    cv2.line(big, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0, 8)
    k = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def disk_kernel(radius):
    """Out-of-focus lens blur."""
    size = 2 * int(np.ceil(radius)) + 1
    big = np.zeros((size * 8, size * 8), np.float32)
    cv2.circle(big, (size * 4, size * 4), round(radius * 8), 1.0, -1)
    k = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def _filter(img, k):
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)


def degrade(img, condition, rng):
    family, level = CONDITIONS[condition]
    if family == "noise":
        return noise(img, level, rng)
    if family == "motion":
        return _filter(img, motion_kernel(level, rng.uniform(0, 180)))
    return _filter(img, disk_kernel(level))
