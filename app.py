import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from PIL import Image

# --- PAGE SETUP ---
st.set_page_config(page_title="Action & Caption AI", layout="centered")

st.markdown("""
    <style>
    .main-title {font-size: 3rem; color: #FF4B4B; text-align: center;}
    .sub-text {text-align: center; color: gray;}
    </style>
    <div class="main-title">Action & Caption</div>
    <div class="sub-text">Upload an image to recognize the action and generate a caption!</div>
    <hr>
""", unsafe_allow_html=True)

# --- LOAD MODELS ---
@st.cache_resource
def load_resources():
    # 1. Load Feature Extractor (ResNet50)
    resnet = ResNet50(include_top=False, weights='imagenet', pooling='avg')
    
    # 2. Load Our Trained Models
    action_model = load_model('action_model.h5')
    caption_model = load_model('caption_model.h5')
    
    # 3. Load Pickle Files
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
        
    return resnet, action_model, caption_model, tokenizer, label_encoder

with st.spinner("Loading AI Models..."):
    resnet, action_model, caption_model, tokenizer, label_encoder = load_resources()

# --- HELPER FUNCTIONS ---
def extract_features(image, model):
    image = image.resize((224, 224))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)
    feature = model.predict(image, verbose=0)
    return feature

def generate_caption(model, tokenizer, feature, max_length=36):
    in_text = 'startseq'
    for i in range(max_length):
        seq = tokenizer.texts_to_sequences([in_text])[0]
        seq = pad_sequences([seq], maxlen=max_length, padding='pre')
        yhat = model.predict([feature, seq], verbose=0)
        yhat = np.argmax(yhat)
        word = tokenizer.index_word.get(yhat)
        if word is None: break
        in_text += " " + word
        if word == 'endseq': break
    return in_text.replace('startseq', '').replace('endseq', '')


# --- MAIN APP UI ---
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    # 1. Image Placeholder
    image_container = st.empty()
    
    image_container.image(image, caption="Uploaded Image", use_container_width=True)
    
    if st.button(" Analyze Image "):
        with st.spinner("Analyzing..."):
            # A. Extract Features
            feature = extract_features(image, resnet)
            
            # B. Predict Action
            action_pred = action_model.predict(feature, verbose=0)
            predicted_action = label_encoder.inverse_transform([np.argmax(action_pred)])[0]
            
            # C. Generate Caption
            caption = generate_caption(caption_model, tokenizer, feature)
            
            # D. Annotate Image
            image_container.image(image, caption=caption, use_container_width=True)
            
            # E. Result Boxes
            st.success("Analysis Complete!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.info(f"**Action Detected:**\n### {predicted_action.upper()}")
            with col2:
                st.warning(f"**Generated Caption:**\n### {caption}")
                
# python -m streamlit run app.py