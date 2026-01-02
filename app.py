import streamlit as st
import numpy as np
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Music Genre Classifier", page_icon="🎵")

st.title("🎵 Music Genre Classification AI")
st.markdown("Upload an audio file (MP3/WAV), and this AI will analyze its spectrogram to predict the genre.")

# ==========================================
# 2. LOAD MODEL (Cached for speed)
# ==========================================
@st.cache_resource
def load_model():
    # Make sure 'my_best_model.keras' is in the same folder as this script
    model = tf.keras.models.load_model('./model/my_best_model.keras')
    return model

try:
    with st.spinner("Loading AI Model..."):
        model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}. Did you save 'my_best_model.keras'?")
    st.stop()

GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop', 
          'jazz', 'metal', 'pop', 'reggae', 'rock']

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
def process_audio(file_path):
    # Load audio
    signal, sr = librosa.load(file_path, sr=22050, duration=30.0)
    
    # Split into 10 segments (Data Augmentation logic)
    segments = []
    SAMPLES_PER_SEGMENT = int(22050 * 30 / 10)
    
    for s in range(10):
        start = SAMPLES_PER_SEGMENT * s
        finish = start + SAMPLES_PER_SEGMENT
        
        if len(signal) >= finish:
            slice_audio = signal[start:finish]
            mfcc = librosa.feature.melspectrogram(y=slice_audio, sr=sr, n_mels=128, fmax=8000)
            mfcc = librosa.power_to_db(mfcc, ref=np.max)
            segments.append(mfcc)
            
    return np.array(segments), signal, sr

# ==========================================
# 4. MAIN UI
# ==========================================
uploaded_file = st.file_uploader("Choose a song...", type=["mp3", "wav"])

if uploaded_file is not None:
    # Save uploaded file temporarily so Librosa can read it
    with open("temp_audio.mp3", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Process
    with st.spinner("Analyzing audio patterns..."):
        segments, signal, sr = process_audio("temp_audio.mp3")
        segments = segments[..., np.newaxis] # Add channel dimension
        
        # Predict
        prediction = model.predict(segments)
        avg_prediction = np.mean(prediction, axis=0)
        
        # Get Top Result
        predicted_index = np.argmax(avg_prediction)
        predicted_genre = GENRES[predicted_index]
        confidence = avg_prediction[predicted_index]

    # Display Results
    st.success(f"Prediction: **{predicted_genre.upper()}** ({confidence*100:.1f}% Confidence)")
    
    # Audio Player
    st.audio(uploaded_file)
    
    # Columns for visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Probability Distribution")
        # Create a bar chart of all probabilities
        fig_prob, ax_prob = plt.subplots()
        sns.barplot(x=avg_prediction * 100, y=GENRES, ax=ax_prob, palette='viridis')
        ax_prob.set_xlabel("Confidence (%)")
        st.pyplot(fig_prob)

    with col2:
        st.subheader("👁️ How the AI sees it")
        # Display the Mel-Spectrogram of the first segment
        fig_spec, ax_spec = plt.subplots()
        img = librosa.display.specshow(segments[0].reshape(128, 130), x_axis='time', y_axis='mel', sr=sr, ax=ax_spec)
        fig_spec.colorbar(img, ax=ax_spec, format='%+2.0f dB')
        ax_spec.set_title(f"Mel-Spectrogram ({predicted_genre})")
        st.pyplot(fig_spec)
        st.caption("This visual pattern is what the CNN analyzes.")

    # Cleanup
    os.remove("temp_audio.mp3")