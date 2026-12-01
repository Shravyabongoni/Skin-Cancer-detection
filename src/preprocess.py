import cv2
import numpy as np

def preprocess_image(img, size=(128, 128)):
    img = cv2.resize(img, size)
    img = img.astype(np.float32) / 255.0
    return img