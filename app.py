import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# 1. Page Config
st.set_page_config(page_title="Ocular AI", layout="wide")
st.title("👁️ Ocular Disease Diagnostic Support")
st.write("Professional AI screening tool powered by MobileNetV2.")

# 2. Load Model (Cached)
@st.cache_resource
def load_model():
    # Streamlit Cloud needs the file in the same folder
    return tf.keras.models.load_model('ocular_mobilenet_model.keras')

try:
    model = load_model()
    st.sidebar.success("System Status: Online")
except:
    st.sidebar.error("Model not found. Please upload .keras file.")

class_names = ['Cataract', 'Diabetic Retinopathy', 'Glaucoma', 'Normal']

# 3. Sidebar Info
st.sidebar.header("About")
st.sidebar.info("This model uses MobileNetV2 to classify retinal fundus images into 4 categories.")

# 4. Main Interface
uploaded_file = st.file_uploader("Upload Retinal Scan (JPG/PNG)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    image = Image.open(uploaded_file)
    with col1:
        st.image(image, caption="Patient Scan", use_container_width=True)
    
    # Preprocessing
    img = image.resize((256, 256))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    # MobileNetV2 preprocessing (rescale to -1 to 1)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    
    # Prediction
    if 'model' in locals():
        with col2:
            st.subheader("Analysis Results")
            with st.spinner('Scanning...'):
                predictions = model.predict(img_array)
                score = tf.nn.softmax(predictions[0])
                result = class_names[np.argmax(score)]
                confidence = 100 * np.max(score)
                
                # Dynamic Results
                if result != 'Normal':
                    st.error(f"⚠️ Detection: {result}")
                    st.write(f"**Confidence:** {confidence:.2f}%")
                    st.write("**Status:** High Priority - Refer to Specialist")
                else:
                    st.success(f"✅ Detection: {result}")
                    st.write(f"**Confidence:** {confidence:.2f}%")
                    st.write("**Status:** Low Priority - Routine Checkup")
