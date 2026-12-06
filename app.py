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

# تحميل النموذج
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "FARIZ_Best.keras",
        custom_objects={"preprocess_input": preprocess_input},
        compile=False,
        safe_mode=False
    )

# تصميم الواجهة
st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #fff8f5 0%, #f8eee9 100%);
    color: #604b50;
}
header {visibility: hidden;}
footer {visibility: hidden;}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.hero {
    background: linear-gradient(135deg, #f3d9d9, #ead9df, #f4e5d8);
    padding: 35px 20px;
    border-radius: 25px;
    text-align: center;
    border: 1px solid #ead0d2;
    margin-bottom: 25px;
}

.hero h1 {
    color: #704e59;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #80656b;
    font-size: 17px;
}

.quote {
    color: #a16f7d;
    font-size: 20px;
    font-weight: bold;
    text-align: center;
    margin: 25px 0;
}

.section {
    background: #fffdfb;
    padding: 25px;
    border-radius: 22px;
    border: 1px solid #efdfe0;
    margin-bottom: 20px;
}

.stButton > button {
    background: linear-gradient(90deg, #c98f9d, #a9798a);
    color: white;
    border: none;
    border-radius: 14px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: #986879;
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: #fffaf8;
    border: 1px dashed #d5a9b3;
    border-radius: 16px;
    padding: 15px;
}

.result {
    background: #f4e5e8;
    border: 1px solid #e7cbd2;
    border-radius: 20px;
    padding: 25px;
    text-align: center;
    margin-top: 20px;
}

.result h2 {
    color: #805565;
}

.small-note {
    text-align: center;
    color: #a17f85;
    font-size: 13px;
    margin-top: 35px;
}
</style>
""", unsafe_allow_html=True)

# الواجهة الرئيسية
st.markdown("""
<div class="hero">
    <h1>🌴 فارز التمور | FARIZ</h1>
    <p>تقنية ذكية تتعرف على هوية تمـرتك</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="quote">لك تمرة هوية ♡</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="section">
    <h3 style="color:#805565; text-align:center;">
        اكتشفي نوع تمرتك
    </h3>
    <p style="text-align:center; color:#94777e;">
        ارفعي صورة للتمور ودعي النظام يتعرف على نوعها
    </p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "اختاري صورة التمر",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="الصورة المرفوعة ♡", width=320)

    if st.button("✨ ابدئي التحليل"):
        try:
            with st.spinner("جاري التعرف على نوع التمر..."):
                model = load_model()

                resized = image.resize((224, 224))
                img_array = np.array(resized, dtype=np.float32)
                img_array = np.expand_dims(img_array, axis=0)

                predictions = model.predict(img_array, verbose=0)[0]

                classes = ["العجوة", "الخلاص", "السكري"]
                index = int(np.argmax(predictions))
                confidence = float(predictions[index]) * 100

            st.markdown(f"""
            <div class="result">
                <p style="color:#9b7180;">النتيجة المتوقعة</p>
                <h2>🌴 {classes[index]}</h2>
                <h3 style="color:#a16f7d;">{confidence:.1f}%</h3>
                <p style="color:#80656b;">نسبة ثقة النموذج في هذا التصنيف</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### نسب التصنيف")
            for name, score in zip(classes, predictions):
                st.write(f"**{name}** — {score * 100:.2f}%")
                st.progress(float(score))

        except Exception as e:
            st.error("حدث خطأ أثناء تحليل الصورة.")
            st.exception(e)

else:
    st.info("بانتظار صورة التمرة لبدء التحليل 🌸")

st.markdown("""
<div class="small-note">
    FARIZ | مشروع تصنيف التمور بالذكاء الاصطناعي
    <br>صُنع بكل عناية ♡
</div>
""", unsafe_allow_html=True)
