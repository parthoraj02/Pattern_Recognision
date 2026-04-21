# ===============================
# Sad → Multi-Emotion Conversion (librosa 0.10+ compatible)
# ===============================

import librosa
import soundfile as sf
import numpy as np
import os

# -------------------------------
# 1️⃣ Load Audio
# -------------------------------
audio_low_path = "/home/partho/Documents/Thesis/KUET Bangla Emotional Speech (KBES) Dataset/Sad (Low)/3-1-0-021.wav"  # Sad-Low
audio_high_path = "/home/partho/Documents/Thesis/KUET Bangla Emotional Speech (KBES) Dataset/Sad (High)/3-2-0-012.wav"  # Sad-High

y_low, sr_low = librosa.load(audio_low_path, sr=None)
y_high, sr_high = librosa.load(audio_high_path, sr=None)

# -------------------------------
# 2️⃣ Emotion Conversion Function
# -------------------------------
def convert_emotion(y, sr, target_emotion, intensity="high"):
    y_out = y.copy()

    if target_emotion.lower() == "neutral":
        # normalize pitch & energy
        y_out *= 1.0
        y_out = librosa.effects.time_stretch(y_out, rate=1.0)

    elif target_emotion.lower() == "happy":
        n_steps = 2 if intensity == "low" else 4
        y_out = librosa.effects.pitch_shift(y_out, sr=sr, n_steps=n_steps)
        scale = 1.3 if intensity == "low" else 1.5
        y_out *= scale
        rate = 1.05 if intensity == "low" else 1.1
        y_out = librosa.effects.time_stretch(y_out, rate=rate)

    elif target_emotion.lower() == "angry":
        n_steps = 3 if intensity == "low" else 5
        y_out = librosa.effects.pitch_shift(y_out, sr=sr, n_steps=n_steps)
        scale = 1.4 if intensity == "low" else 1.7
        y_out *= scale
        factor = 2.0 if intensity == "low" else 2.5
        y_out = np.tanh(factor * y_out)
        rate = 1.05 if intensity == "low" else 1.1
        y_out = librosa.effects.time_stretch(y_out, rate=rate)

    elif target_emotion.lower() == "disgust":
        n_steps = 1 if intensity == "low" else 2
        y_out = librosa.effects.pitch_shift(y_out, sr=sr, n_steps=n_steps)
        scale = 1.0 if intensity == "low" else 1.3
        y_out *= scale
        factor = 1.5 if intensity == "low" else 2.0
        y_out = np.tanh(factor * y_out)
        rate = 1.0
        y_out = librosa.effects.time_stretch(y_out, rate=rate)

    else:
        print("Target emotion not recognized.")

    return y_out

# -------------------------------
# 3️⃣ Define Targets
# -------------------------------
targets = [
    ("neutral", "high"),
    ("happy", "low"),
    ("happy", "high"),
    ("angry", "low"),
    ("angry", "high"),
    ("disgust", "low"),
    ("disgust", "high")
]

# -------------------------------
# 4️⃣ Create output folder
# -------------------------------
output_dir = "sad_conversion_outputs"
os.makedirs(output_dir, exist_ok=True)

# -------------------------------
# 5️⃣ Convert Sad-Low → Targets
# -------------------------------
for emo, inten in targets:
    y_conv = convert_emotion(y_low, sr_low, emo, intensity=inten)
    sf.write(os.path.join(output_dir, f"sad_low_to_{emo}_{inten}.wav"), y_conv, sr_low)

# -------------------------------
# 6️⃣ Convert Sad-High → Targets
# -------------------------------
for emo, inten in targets:
    y_conv = convert_emotion(y_high, sr_high, emo, intensity=inten)
    sf.write(os.path.join(output_dir, f"sad_high_to_{emo}_{inten}.wav"), y_conv, sr_high)

print("✅ All conversions done! Check folder:", output_dir)
