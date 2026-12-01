import streamlit as st, cv2, numpy as np, os
from PIL import Image
from src.preprocess import preprocess_image
from src.wavelet import dwt_features

st.title("Automatic Skin Cancer Detection")
st.write("Wavelet-Based CNN + U-Net Segmentation | ISIC Dataset")
st.write("For educational demo only - not medical diagnosis")

uploaded = st.file_uploader("Upload Dermoscopic Image", type=['jpg', 'png', 'jpeg'])
if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Input Image")
    if os.path.exists('outputs/skin_cancer_merged.keras'):
        from src.cnn import build_wavelet_cnn
        model = build_wavelet_cnn()
        model.load_weights('outputs/skin_cancer_merged.keras')
        
        arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        x = dwt_features(preprocess_image(arr))
        p = float(model.predict(np.expand_dims(x, 0))[0][0])
        st.success(f"Prediction: {'Malignant' if p > 0.45 else 'Benign'} | Probability: {p:.2f}")
    else:
        st.warning("Run python train.py first to create model")