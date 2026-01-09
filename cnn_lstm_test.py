import cv2
import numpy as np
import onnxruntime as ort
import sys
import os
import librosa
import warnings
from collections import deque
from moviepy import VideoFileClip
import mediapipe as mp

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ==========================================
# 0. STRICT CONFIGURATION (Source: modeling.py)
# ==========================================
# Your provided code confirms: "REAL" if prediction == 1
INDEX_FAKE = 0
INDEX_REAL = 1

# THRESHOLDS
GLOBAL_THRESHOLD = 0.50
# If any single sequence is > 80% fake, we flag the whole video.
# This prevents "mostly real" videos from hiding a short deepfake clip.
PEAK_THRESHOLD = 0.80  

# MODEL SPECS (Source: config.json)
IM_SIZE = 112
SEQ_LEN = 20
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

# OPTIMIZATION
# Process every 2nd frame. Increases speed by 2x without losing temporal context.
SKIP_FRAMES = 2

# ==========================================
# 1. Temporal Video Stream (ResNext50 + LSTM)
# ==========================================
class TemporalVideoStream:
    def __init__(self, model_path='models/deepfake_temporal_20f.onnx'):
        if not os.path.exists(model_path):
            print(f"[!] Error: Model {model_path} not found.")
            sys.exit(1)

        sess_opts = ort.SessionOptions()
        # Threading optimization for CPU
        sess_opts.intra_op_num_threads = 2
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        
        # Priority: CUDA (Nvidia) -> ROcm (AMD) -> CPU
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        
        try:
            self.session = ort.InferenceSession(model_path, sess_opts, providers=providers)
        except Exception as e:
            print(f"[!] Warning: GPU failed, falling back to CPU. Error: {e}")
            self.session = ort.InferenceSession(model_path, sess_opts, providers=['CPUExecutionProvider'])
            
        self.input_name = self.session.get_inputs()[0].name
        self.frame_buffer = deque(maxlen=SEQ_LEN)

    def predict(self, face_crop):
        # 1. Preprocess (Matches 'preprocess_frame' logic)
        img = cv2.resize(face_crop, (IM_SIZE, IM_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = np.transpose(img, (2, 0, 1))

        self.frame_buffer.append(img)
        
        # 2. Inference (Only when buffer is full)
        if len(self.frame_buffer) == SEQ_LEN:
            input_seq = np.array(self.frame_buffer).astype(np.float32)
            input_seq = np.expand_dims(input_seq, axis=0) # [1, 20, 3, 112, 112]

            outputs = self.session.run(None, {self.input_name: input_seq})
            logits = outputs[0][0]
            
            # 3. Softmax
            exp_l = np.exp(logits - np.max(logits))
            probs = exp_l / np.sum(exp_l)
            
            # 4. Strict Logic: Return Probability of FAKE (Index 0)
            return probs[INDEX_FAKE]
            
        return 0.0 # Buffering

# ==========================================
# 2. Audio Stream (Spectral Analysis)
# ==========================================
class AudioStream:
    def __init__(self, model_path='models/audio_deepfake.onnx'):
        try:
            self.session = ort.InferenceSession(model_path)
            self.has_model = True
            self.input_name = self.session.get_inputs()[0].name
        except:
            self.has_model = False

    def predict(self, audio_path):
        if not self.has_model: return 0.0
        try:
            speech, _ = librosa.load(audio_path, sr=16000)
            if np.max(np.abs(speech)) < 0.01: return 0.0
            
            input_t = speech[np.newaxis, :].astype(np.float32)
            outputs = self.session.run(None, {self.input_name: input_t})
            logits = outputs[0][0] / 2.5 # Temp scaling
            probs = np.exp(logits) / np.sum(np.exp(logits))
            # Assuming Index 0 is Fake for Audio based on standard datasets
            return probs[0] 
        except:
            return 0.0

# ==========================================
# 3. Main Logic
# ==========================================
def run_scanner(video_path):
    print(f"\n[*] Scanning: {video_path}")
    print(f"[*] Strict Mode Active: Index {INDEX_FAKE} = FAKE")
    
    # --- Audio Phase ---
    audio_score = 0.0
    has_audio = False
    try:
        clip = VideoFileClip(video_path)
        if clip.audio:
            clip.audio.write_audiofile("temp.wav", logger=None, fps=16000)
            audio_score = AudioStream().predict("temp.wav")
            has_audio = True
            clip.close()
            os.remove("temp.wav")
            print(f" >> Audio Fakeness: {audio_score:.1%}")
    except: pass

    # --- Video Phase ---
    video_engine = TemporalVideoStream()
    # Mediapipe is much faster than transformers for tracking
    mp_face = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    cap = cv2.VideoCapture(video_path)
    
    video_scores = []
    frame_count = 0
    max_fake_score = 0.0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame_count += 1
        if frame_count % SKIP_FRAMES != 0: continue
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_face.process(rgb)
        
        if results.detections:
            best = max(results.detections, key=lambda x: x.score[0])
            b = best.location_data.relative_bounding_box
            h, w = frame.shape[:2]
            
            # Padding: 20% to capture chin/forehead artifacts
            p = 0.20 
            x1 = int((b.xmin - (b.width * p)) * w)
            y1 = int((b.ymin - (b.height * p)) * h)
            x2 = int((b.xmin + b.width + (b.width * p)) * w)
            y2 = int((b.ymin + b.height + (b.height * p)) * h)
            
            crop = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
            
            if crop.size > 0:
                fake_prob = video_engine.predict(crop)
                
                # Only log valid predictions (after buffer fills)
                if len(video_engine.frame_buffer) == SEQ_LEN:
                    video_scores.append(fake_prob)
                    if fake_prob > max_fake_score:
                        max_fake_score = fake_prob
                
                # UI Rendering
                is_buffering = len(video_engine.frame_buffer) < SEQ_LEN
                
                # Dynamic Color: Green (Real) -> Red (Fake)
                if fake_prob > 0.5: color = (0, 0, 255) 
                else: color = (0, 255, 0)
                
                label = "BUFFERING" if is_buffering else f"FAKE: {fake_prob:.1%}"
                if not is_buffering and fake_prob > 0.8: label += " (!)" 
                    
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1-10), 0, 0.6, color, 2)

        cv2.imshow('Strict Forensic Scanner', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()
    
    # --- Final Decision Logic ---
    avg_video = np.mean(video_scores) if video_scores else 0.0
    
    print("\n" + "#"*60)
    print(f"{'STRICT FORENSIC REPORT':^60}")
    print("#"*60)
    print(f" Average Fake Probability: {avg_video:.1%}")
    print(f" Peak Fake Probability:    {max_fake_score:.1%} <--- CRITICAL")
    print(f" Audio Fakeness:           {audio_score:.1%}")
    print("-" * 60)
    
    # DECISION MATRIX
    
    
    if audio_score > 0.8:
        verdict = "DEEPFAKE (Audio Evidence)"
    elif avg_video > 0.5:
        verdict = "DEEPFAKE (Visual Consistency)"
    elif max_fake_score > PEAK_THRESHOLD:
        verdict = "DEEPFAKE (Temporal Artifacts Detected)"
    else:
        verdict = "GENUINE VIDEO"
        
    print(f" FINAL VERDICT: {verdict}")
    print("#"*60 + "\n")

if __name__ == "__main__":
    if len(sys.argv) > 1: run_scanner(sys.argv[1])
    else: print("Usage: python scanner.py video.mp4")