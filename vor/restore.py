"""Restoration methods. Each takes and returns an RGB uint8 image."""
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from .nafnet import NAFNet

WEIGHTS = Path(__file__).resolve().parent.parent / "weights"
MODELS = {
    # Official test configs: SIDD uses global pooling, GoPro uses the 384 px local window.
    "nafnet_denoise": ("nafnet-sidd-width32.safetensors",
                       dict(width=32, enc=[2, 2, 4, 8], mid=12, dec=[2, 2, 2, 2])),
    "nafnet_deblur": ("nafnet-gopro-width64.safetensors",
                      dict(width=64, enc=[1, 1, 1, 28], mid=1, dec=[1, 1, 1, 1], window=384)),
}
# The GoPro model can diverge on sharp dark-on-white text: raw outputs reach the thousands
# instead of staying near 0..1. Anything past this limit counts as a failed restoration.
PEAK_LIMIT = 2.0
_loaded = {}


def nafnet(img, name):
    return nafnet_with_peak(img, name)[0]


def nafnet_with_peak(img, name):
    """Restored image and the largest absolute raw output, before clipping to 0..1."""
    if name not in _loaded:
        file, cfg = MODELS[name]
        net = NAFNet(**cfg)
        net.load_state_dict(load_file(WEIGHTS / file), strict=True)
        _loaded[name] = net.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    net = _loaded[name]
    device = next(net.parameters()).device
    x = torch.from_numpy(img.copy()).permute(2, 0, 1)[None].float().to(device) / 255
    with torch.inference_mode():
        raw = net(x)[0]
        y = raw.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return (y * 255 + 0.5).astype(np.uint8), float(raw.abs().max())


def nafnet_guarded(img, name="nafnet_deblur"):
    """NAFNet, but keep the input when the network diverges."""
    out, peak = nafnet_with_peak(img, name)
    return out if peak <= PEAK_LIMIT else img


def classic_denoise(img):
    """OpenCV non-local means, strength set from a noise estimate of the image itself."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    sigma = np.median(np.abs(cv2.filter2D(gray, -1, k))) / (0.6745 * 6)
    h = float(np.clip(1.2 * sigma, 1, 60))
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 5, 15)


def classic_deblur(img):
    """Unsharp mask, the usual one-line fix."""
    soft = cv2.GaussianBlur(img, (0, 0), 2.0)
    return cv2.addWeighted(img, 2.5, soft, -1.5, 0)


def restore(img, method):
    if method == "none":
        return img
    if method in MODELS:
        return nafnet(img, method)
    if method == "nafnet_deblur_guarded":
        return nafnet_guarded(img)
    return {"classic_denoise": classic_denoise, "classic_deblur": classic_deblur}[method](img)
