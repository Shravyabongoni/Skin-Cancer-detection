import sys, cv2, numpy as np
from src.cnn import build_wavelet_cnn
from src.preprocess import preprocess_image
from src.wavelet import dwt_features
m = build_wavelet_cnn()
m.load_weights('outputs/skin_cancer_merged.keras')
img = cv2.imread(sys.argv[1])
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
x = dwt_features(preprocess_image(img))
p = float(m.predict(np.expand_dims(x, 0))[0][0])
print(f"Prediction: {'Malignant' if p>0.4 else 'Benign'} | Prob: {p:.3f}")