import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ===============================
# Configuration de la page
# ===============================
st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Brain Tumor Detection")
st.markdown("Upload an MRI image to detect the tumor type")

# ===============================
# Charger le modèle
# ===============================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("brain_tumor_vgg16_model.h5")

model = load_model()

# ===============================
# ORDRE DES CLASSES (DOIT MATCHER class_indices)
# ===============================
class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary Tumor']

# ===============================
# Upload image
# ===============================
uploaded_file = st.file_uploader(
    "📤 Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Affichage image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI Image", width=350)

    # ===============================
    # Prétraitement (IDENTIQUE à l'entraînement)
    # ===============================
    img = image.resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ===============================
    # Prédiction
    # ===============================
    if st.button("🔍 Predict Tumor"):
        with st.spinner("Analyzing MRI image..."):
            predictions = model.predict(img_array)
            predicted_class = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class] * 100

        # ===============================
        # Résultat
        # ===============================
        st.success(f"**Prediction:** {class_names[predicted_class]}")
        st.info(f"**Confidence:** {confidence:.2f}%")

        # ===============================
        # Détails probabilités
        # ===============================
        st.subheader("Prediction Probabilities")
        for i, class_name in enumerate(class_names):
            st.write(f"{class_name}: {predictions[0][i]*100:.2f}%")
