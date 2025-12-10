import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

model = tf.keras.models.load_model("brain_tumor_model.h5")

st.title(" Brain Tumor Detection App")
st.write("Upload an MRI image to check if it contains a tumor.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = image.load_img(uploaded_file, target_size=(64, 64))
    st.image(img, caption="Uploaded Image", width=250)

    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        st.error("Tumor Detected!")
    else:
        st.success(" No Tumor Found!")
