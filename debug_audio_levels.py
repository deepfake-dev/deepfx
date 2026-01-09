import os
import numpy as np
import librosa
import onnxruntime as ort
from moviepy import VideoFileClip

# Settings
VIDEO_PATH = "me2.mp4" # <--- PUT YOUR VIDEO FILENAME HERE
MODEL_PATH = "audio_deepfake.onnx"

print(f"--- DIAGNOSTIC MODE ---")
print(f"Target: {VIDEO_PATH}")

# 1. Extract Audio
temp_wav = "audio.wav"
try:
    clip = VideoFileClip(VIDEO_PATH)
    if not clip.audio:
        print("ERROR: Video has no audio track!")
        exit()
    clip.audio.write_audiofile(temp_wav, logger=None)
except Exception as e:
    print(f"ERROR extracting audio: {e}")
    exit()

# 2. Analyze Raw Signal
y, sr = librosa.load(temp_wav, sr=16000)
max_amp = np.max(np.abs(y))
avg_amp = np.mean(np.abs(y))

print("\n[AUDIO HEALTH CHECK]")
print(f"Sample Rate: {sr} Hz (Required: 16000 Hz)")
print(f"Duration:    {len(y)/sr:.2f} seconds")
print(f"Max Amplitude: {max_amp:.4f}")
print(f"Avg Amplitude: {avg_amp:.4f}")

if max_amp < 0.05:
    print("WARNING: Audio is extremely quiet. AI will likely hallucinate and guess FAKE.")
elif max_amp > 0.95:
    print("WARNING: Audio is clipping (too loud). AI will likely misinterpret distortion as FAKE.")
else:
    print("STATUS: Volume levels look healthy.")

# 3. Run AI Prediction
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name
input_tensor = y[np.newaxis, :].astype(np.float32)

# Slice to first 5 seconds to avoid memory issues
if input_tensor.shape[1] > 16000*5:
    input_tensor = input_tensor[:, :16000*5]

outputs = session.run(None, {input_name: input_tensor})
logits = outputs[0][0]
probs = np.exp(logits - np.max(logits)) / np.sum(np.exp(logits - np.max(logits)))

print("\n[AI BRAIN DUMP]")
print(f"Raw Logits: {logits}")
print(f"Softmax:    {probs}")
print(f"Index 0 (Fake?): {probs[0]:.4f}")
print(f"Index 1 (Real?): {probs[1]:.4f}")

# Cleanup
if os.path.exists(temp_wav): os.remove(temp_wav)