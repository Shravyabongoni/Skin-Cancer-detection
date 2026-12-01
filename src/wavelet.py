import pywt
import numpy as np
import cv2

def dwt_features(img):
    gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    coeffs = pywt.wavedec2(gray, 'haar', level=2)
    ll = coeffs[0] / 255.0
    ll = cv2.resize(ll, (128, 128))
    out = np.stack([img[:, :, 0], img[:, :, 1], img[:, :, 2], ll], axis=-1)
    return out.astype(np.float32)