# ===============================
# Sad → Multi-Emotion Visualization (Safe Load)
# ===============================

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import warnings

# Suppress librosa warnings (PySoundFile fallback)
warnings.filterwarnings("ignore")

# -------------------------------
# 1️⃣ List of audio files
# -------------------------------
files = [
    "/home/partho/PycharmProjects/PatternRecognation/pattern assignment/sad_conversion_outputs/3-1-0-021.wav",
    "sad_low_to_neutral_high.wav",
    "sad_low_to_happy_low.wav",
    "sad_low_to_happy_high.wav",
    "sad_low_to_angry_low.wav",
    "sad_low_to_angry_high.wav",
    "sad_low_to_disgust_low.wav",
    "sad_low_to_disgust_high.wav",
    "/home/partho/PycharmProjects/PatternRecognation/pattern assignment/sad_conversion_outputs/3-2-0-012.wav",
    "sad_high_to_neutral_high.wav",
    "sad_high_to_happy_low.wav",
    "sad_high_to_happy_high.wav",
    "sad_high_to_angry_low.wav",
    "sad_high_to_angry_high.wav",
    "sad_high_to_disgust_low.wav",
    "sad_high_to_disgust_high.wav"
]

# -------------------------------
# 2️⃣ Waveform Overlay Plot
# -------------------------------
plt.figure(figsize=(15, 6))

for file in files:
    # Safe load: fallback to audioread if PySoundFile fails
    y, sr = librosa.load(file, sr=None, dtype=np.float32)
    plt.plot(np.linspace(0, len(y) / sr, len(y)), y, label=file.split('/')[-1])

plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("Waveform Comparison: Sad(L/H) → All Emotions")
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()

# -------------------------------
# 3️⃣ Spectrogram Subplots
# -------------------------------
plt.figure(figsize=(15, 20))

for i, file in enumerate(files):
    y, sr = librosa.load(file, sr=None, dtype=np.float32)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)

    plt.subplot(len(files), 1, i + 1)
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    plt.title(file.split('/')[-1])

plt.tight_layout()
plt.show()
