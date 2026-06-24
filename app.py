import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.preprocessing import image

st.title("Face Mask Recognition App")
model=tf.keras.models.load_model("mask.keras")
uploaded_file=st.file_uploader("Upload an image",type=["jpg","jpeg","png"])

if uploaded_file is not None:
    
    st.image(uploaded_file,caption="Uploaded Image",width=300)
    img=Image.open(uploaded_file)
    img=img.resize((150,150))
    img_array=image.img_to_array(img)
    img_array=img_array/255.0
    img_array=np.expand_dims(img_array,axis=0)
    prediction=model.predict(img_array)
  
    if prediction[0][0] > 0.5:
        st.write("Prediction: Without Mask 😷")
    else:
        st.write("Prediction: With Mask ✅")



camera_image = st.camera_input("Take a Photo")

if camera_image is not None:

    st.image(camera_image, caption="Captured Image", width=300)

    img = Image.open(camera_image)

    img = img.resize((150, 150))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    confidence = prediction[0][0]

    if confidence > 0.5:
        st.success(f"Without Mask 😷 ({confidence:.2%})")
    else:
        st.success(f"With Mask ✅ ({(1-confidence):.2%})")