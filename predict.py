import numpy as np
import librosa
import tensorflow as tf

# 1. Load your saved model
model = tf.keras.models.load_model('.\model\my_best_model.keras')
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop', 
          'jazz', 'metal', 'pop', 'reggae', 'rock']

def predict_song(song_path):
    print(f"Analyzing: {song_path}...")
    
    # 2. Load audio (first 30 seconds)
    try:
        signal, sr = librosa.load(song_path, sr=22050, duration=30.0)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # 3. We need to split the song into 10 segments (just like training)
    #    and take the average prediction of all segments.
    segments = []
    SAMPLES_PER_SEGMENT = int(22050 * 30 / 10) # 3 seconds per segment
    
    for s in range(10):
        start = SAMPLES_PER_SEGMENT * s
        finish = start + SAMPLES_PER_SEGMENT
        
        if len(signal) >= finish:
            slice_audio = signal[start:finish]
            
            # Create Spectrogram
            mfcc = librosa.feature.melspectrogram(y=slice_audio, sr=sr, n_mels=128, fmax=8000)
            mfcc = librosa.power_to_db(mfcc, ref=np.max)
            segments.append(mfcc)

    # 4. Prepare for Model
    segments = np.array(segments)
    segments = segments[..., np.newaxis] # Add channel dimension
    
    # 5. Predict
    prediction = model.predict(segments)
    
    # Average the confidence scores across all 10 segments
    avg_prediction = np.mean(prediction, axis=0)
    predicted_index = np.argmax(avg_prediction)
    confidence = avg_prediction[predicted_index]
    
    print(f"\n🎵 Prediction: {GENRES[predicted_index].upper()}")
    print(f"📊 Confidence: {confidence*100:.2f}%")
    
    # Show top 3 guesses
    print("\nTop 3 Probabilities:")
    top_3_indices = np.argsort(avg_prediction)[-3:][::-1]
    for i in top_3_indices:
        print(f"  {GENRES[i]}: {avg_prediction[i]*100:.2f}%")

# =========================================
# TEST YOUR OWN SONG HERE
# =========================================
# Replace this with the path to any MP3/WAV file on your computer
song_path = r"E:\visionA\internship\project\music\alan_walker.mp3"
predict_song(song_path)