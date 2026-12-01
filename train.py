import os, glob, numpy as np, cv2
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from src.preprocess import preprocess_image
from src.wavelet import dwt_features
from src.cnn import build_wavelet_cnn
from src.unet import build_unet

def load_data():
    X, y = [], []
    for label, name in [(0, 'benign'), (1, 'malignant')]:
        files = glob.glob(f'data/train/{name}/*.*')
        for f in files:
            img = cv2.imread(f)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            X.append(dwt_features(preprocess_image(img)))
            y.append(label)
    if len(X) < 20:
        print("No ISIC data found -> using synthetic demo data")
        for i in range(200):
            img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
            if i % 2 == 1:
                cv2.circle(img, (64, 64), 30, (0, 0, 0), -1)
            X.append(dwt_features(preprocess_image(img)))
            y.append(i % 2)
    return np.array(X), np.array(y)

X, y = load_data()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train: {X_train.shape} Test: {X_test.shape}")

unet = build_unet()
print("U-Net built:", unet.count_params(), "params")

model = build_wavelet_cnn()
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=5, batch_size=32)
os.makedirs('outputs', exist_ok=True)
model.save('outputs/skin_cancer_merged.keras')
pred = (model.predict(X_test) > 0.45).astype(int).flatten()
print(classification_report(y_test, pred, target_names=['Benign', 'Malignant']))
print("AUC:", roc_auc_score(y_test, model.predict(X_test)))
print("Training Done! Model saved in outputs/")