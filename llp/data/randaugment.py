"""RandAugment for uint8 images of shape (H, W, 3) or (H, W)."""
import cv2
import numpy as np

FILL = (128, 128, 128)
MAX_LEVEL = 10


def _per_channel(img, fn):
    return cv2.merge([fn(channel) for channel in cv2.split(img)])


def _lut(table, img):
    return np.clip(table, 0, 255).astype(np.uint8)[img]


def _warp(img, matrix):
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32(matrix), (w, h), borderValue=FILL, flags=cv2.INTER_LINEAR)


def _signed(value):
    return -value if np.random.random() > 0.5 else value


def identity(img, level):
    return img


def autocontrast(img, level):
    def tune(channel):
        low, high = int(channel.min()), int(channel.max())
        if high <= low:
            return channel
        scale = 255 / (high - low)
        return _lut(np.arange(256) * scale - low * scale, channel)

    return _per_channel(img, tune)


def equalize(img, level):
    def tune(channel):
        hist = cv2.calcHist([channel], [0], None, [256], [0, 256])
        step = np.sum(hist[hist != 0][:-1]) // 255
        if step == 0:
            return channel
        shifted = np.empty_like(hist)
        shifted[0] = step // 2
        shifted[1:] = hist[:-1]
        return _lut(np.cumsum(shifted) // step, channel)

    return _per_channel(img, tune)


def rotate(img, level):
    degree = level / MAX_LEVEL * 30
    if np.random.random() < 0.5:
        degree = -degree
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degree, 1)
    return cv2.warpAffine(img, matrix, (w, h), borderValue=FILL)


def solarize(img, level):
    threshold = int(level / MAX_LEVEL * 256)
    values = np.arange(256)
    return _lut(np.where(values < threshold, values, 255 - values), img)


def _enhance_factor(level):
    return level / MAX_LEVEL * 1.8 + 0.1


def color(img, level):
    factor = _enhance_factor(level)
    if img.ndim == 2:
        return (img * factor).clip(0, 255).astype(np.uint8)
    matrix = np.float32([
        [0.886, -0.114, -0.114],
        [-0.587, 0.413, -0.587],
        [-0.299, -0.299, 0.701],
    ]) * factor + np.float32([[0.114], [0.587], [0.299]])
    return np.matmul(img, matrix).clip(0, 255).astype(np.uint8)


def contrast(img, level):
    factor = _enhance_factor(level)
    mean = np.sum(np.mean(img, axis=(0, 1)) * np.array([0.114, 0.587, 0.299]))
    return _lut((np.arange(256) - mean) * factor + mean, img)


def brightness(img, level):
    return _lut(np.arange(256, dtype=np.float32) * _enhance_factor(level), img)


def sharpness(img, level):
    factor = _enhance_factor(level)
    kernel = np.ones((3, 3), dtype=np.float32)
    kernel[1, 1] = 5
    kernel /= 13
    smooth = cv2.filter2D(img, -1, kernel).astype(np.float32)[1:-1, 1:-1]
    out = img.astype(np.float32)
    out[1:-1, 1:-1] = smooth + factor * (out[1:-1, 1:-1] - smooth)
    return out.astype(np.uint8)


def shear_x(img, level):
    return _warp(img, [[1, _signed(level / MAX_LEVEL * 0.3), 0], [0, 1, 0]])


def shear_y(img, level):
    return _warp(img, [[1, 0, 0], [_signed(level / MAX_LEVEL * 0.3), 1, 0]])


def translate_x(img, level):
    return _warp(img, [[1, 0, -_signed(level / MAX_LEVEL * 10.0)], [0, 1, 0]])


def translate_y(img, level):
    return _warp(img, [[1, 0, 0], [0, 1, -_signed(level / MAX_LEVEL * 10.0)]])


def posterize(img, level):
    bits = int(level / MAX_LEVEL * 4)
    return np.bitwise_and(img, np.uint8((255 << (8 - bits)) & 0xFF))


def cutout(img, size=16):
    h, w = img.shape[:2]
    rh, rw = np.random.random(2)
    ch, cw, half = int(rh * h), int(rw * w), size // 2
    out = img.copy()
    out[max(ch - half, 0):min(ch + half, h), max(cw - half, 0):min(cw + half, w)] = FILL[0]
    return out


OPS = {
    "Identity": identity,
    "AutoContrast": autocontrast,
    "Equalize": equalize,
    "Rotate": rotate,
    "Solarize": solarize,
    "Color": color,
    "Contrast": contrast,
    "Brightness": brightness,
    "Sharpness": sharpness,
    "ShearX": shear_x,
    "TranslateX": translate_x,
    "TranslateY": translate_y,
    "Posterize": posterize,
    "ShearY": shear_y,
}


class RandAugment:
    """Apply `n` random operations at strength `m`, each with probability 0.5, then Cutout."""

    def __init__(self, n=2, m=10):
        self.n, self.m = n, m

    def __call__(self, img):
        for name in np.random.choice(list(OPS), self.n):
            if np.random.random() <= 0.5:
                img = OPS[name](img, self.m)
        return cutout(img)
