import os
import librosa
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================
# Your specific path that worked in the logs
DATASET_PATH = r"E:\visionA\internship\project\genres" 

SAMPLE_RATE = 22050
DURATION = 30  
SAMPLES_PER_TRACK = SAMPLE_RATE * DURATION
SEGMENTS = 10 
SAMPLES_PER_SEGMENT = int(SAMPLES_PER_TRACK / SEGMENTS)

# ==========================================
# 2. DATA PREPROCESSING & FEATURE EXTRACTION
# ==========================================
def load_data(dataset_path):
    data = []
    labels = []
    
    genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 
              'jazz', 'metal', 'pop', 'reggae', 'rock']
    
    print(f"Searching in: {dataset_path}")
    print("Processing audio files... this may take a few minutes.")
    
    for i, (dirpath, dirnames, filenames) in enumerate(os.walk(dataset_path)):
        if dirpath == dataset_path:
            continue
            
        head, semantic_label = os.path.split(dirpath)
        
        if semantic_label not in genres:
            continue

        print(f"Processing Genre: {semantic_label} | Found {len(filenames)} files.")
        label_index = genres.index(semantic_label)

        for f in filenames:
            file_path = os.path.join(dirpath, f)
            
            # Check for .wav or .au (case insensitive)
            if not f.lower().endswith(('.wav', '.au')):
                continue

            try:
                # Load audio file
                signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)
                
                # Process segments (Data Augmentation)
                for s in range(SEGMENTS):
                    start_sample = SAMPLES_PER_SEGMENT * s
                    finish_sample = start_sample + SAMPLES_PER_SEGMENT

                    if len(signal) >= finish_sample:
                        segment = signal[start_sample:finish_sample]
                        
                        # Create Mel-Spectrogram
                        mfcc = librosa.feature.melspectrogram(y=segment, sr=sr, n_mels=128, fmax=8000)
                        mfcc = librosa.power_to_db(mfcc, ref=np.max) 
                        
                        data.append(mfcc)
                        labels.append(label_index)
            except Exception as e:
                print(f"   Error processing {f}: {e}")

    return np.array(data), np.array(labels), genres

# Load Data
X, y, genre_names = load_data(DATASET_PATH)

# Safety check
if len(X) == 0:
    print("\n[CRITICAL ERROR] No audio data was loaded. Check your path!")
    exit()

# Reshape for CNN (Samples, Freq, Time, Channels)
X = X[..., np.newaxis]

print(f"\nData Shape: {X.shape}")
print(f"Labels Shape: {y.shape}")

# Split Data (Train / Val / Test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# ==========================================
# 3. BUILD THE OPTIMIZED CNN MODEL
# ==========================================
# L2 Regularization prevents "memorizing" the training data
reg_strength = 0.001

model = Sequential([
    Input(shape=(X.shape[1], X.shape[2], 1)),
    
    # Block 1
    Conv2D(32, (3, 3), activation='relu', kernel_regularizer=l2(reg_strength)),
    MaxPooling2D((2, 2)),
    BatchNormalization(),

    # Block 2
    Conv2D(64, (3, 3), activation='relu', kernel_regularizer=l2(reg_strength)),
    MaxPooling2D((2, 2)),
    BatchNormalization(),

    # Block 3
    Conv2D(128, (3, 3), activation='relu', kernel_regularizer=l2(reg_strength)),
    MaxPooling2D((2, 2)),
    BatchNormalization(),
    
    # Block 4
    Conv2D(256, (3, 3), activation='relu', kernel_regularizer=l2(reg_strength)),
    MaxPooling2D((2, 2)),
    BatchNormalization(),

    Flatten(),
    
    # Dense Layer with High Dropout
    Dense(256, activation='relu', kernel_regularizer=l2(reg_strength)),
    Dropout(0.5), # 50% Dropout forces the model to be more robust
    
    # Output Layer
    Dense(10, activation='softmax')
])

optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer,
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# ==========================================
# 4. TRAIN WITH INTELLIGENT CALLBACKS
# ==========================================
# EarlyStopping: Stop if validation accuracy doesn't improve for 10 epochs
early_stop = EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True)

# ReduceLROnPlateau: Slow down learning rate if accuracy gets stuck
reduce_lr = ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=5, min_lr=0.00001)

print("\nStarting Optimized Training...")
history = model.fit(X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=70, 
                    batch_size=32,
                    callbacks=[early_stop, reduce_lr])

# ==========================================
# 5. EVALUATION
# ==========================================
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
print(f'\nFinal Test Accuracy: {test_acc*100:.2f}%')

# Plot training history
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Accuracy (Closer lines = Better Generalization)')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss')
plt.legend()
plt.show()


# Save the entire model to a HDF5 file
model.save('.\model\my_best_model.keras')
print("Model saved successfully as 'my_best_model.keras'")

