import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

st.set_page_config(
    page_title="فارز التمور | FARIZ",
    page_icon="🌴",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "FARIZ_Best.keras",
        custom_objects={"preprocess_input": preprocess_input},
        compile=False,
        safe_mode=False
    )

st.title("🌴 فارز التمور | FARIZ")
st.subheader("نظام ذكي لتصنيف أنواع التمور")
st.write("ارفعي صورة التمر لمعرفة نوعه.")

uploaded_file = st.file_uploader(
    "اختاري صورة التمر",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="الصورة المرفوعة", width=300)

    if st.button("تحليل الصورة"):
        with st.spinner("جاري تحليل الصورة..."):
            model = load_model()

            resized = image.resize((224, 224))
            img_array = np.array(resized, dtype=np.float32)
            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(img_array, verbose=0)[0]

            classes = ["العجوة", "الخلاص", "السكري"]
            index = int(np.argmax(predictions))

            st.success(f"النوع المتوقع: {classes[index]}")
            st.write("نسب التصنيف:")

            for name, score in zip(classes, predictions):
                st.write(f"{name}: {score * 100:.2f}%")
