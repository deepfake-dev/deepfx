import cv2
import numpy as np
import onnxruntime as ort
import sys
import os
import librosa
import warnings
import time
from moviepy import VideoFileClip
import mediapipe as mp
import cv2
import numpy as np

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ==========================================
# 0. CONFIGURATION
# ==========================================
# VIDEO MODEL SETTINGS (Dima806)
# Set True if Index 0 is Real. Set False if Index 0 is Fake.
VIDEO_REAL_IS_INDEX_0 = False

# AUDIO MODEL SETTINGS (MelodyMachine)
# Usually Index 0 is Fake, Index 1 is Real.
AUDIO_FAKE_IS_INDEX_0 = True

# FUSION SETTINGS
# How much do we trust video vs audio?
# Deepfakes often have bad audio, but visual artifacts are more common.
WEIGHT_VIDEO = 0.6
WEIGHT_AUDIO = 0.4

# THRESHOLD
# Above this score -> DEEPFAKE
GLOBAL_THRESHOLD = 0.50

# ==========================================
# 1. Video Stream (Visual Forensics)
# ==========================================
class VideoStream:
    def __init__(self, model_path='models/deepfake_int8.onnx'):
        # Fallback to float32 if int8 missing
        if not os.path.exists(model_path):
            if os.path.exists('models/deepfake.onnx'):
                model_path = 'models/deepfake.onnx'
            else:
                print(f"[!] Critical: Video model {model_path} not found.")
                sys.exit(1)

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        self.session = ort.InferenceSession(model_path, sess_opts)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_size = (224, 224)

    def predict(self, face_crop):
        # Preprocess (ViT Normalization: 0.5 mean/std)
        img = cv2.resize(face_crop, self.input_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img / 255.0
        img = (img - 0.5) / 0.5
        img = np.transpose(img, (2, 0, 1))
        input_tensor = np.expand_dims(img, axis=0).astype(np.float32)
        
        # Inference
        outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
        logits = outputs[0][0]
        
        # Stable Softmax
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        
        # Return probability of FAKE
        if VIDEO_REAL_IS_INDEX_0:
            return probs[1] # Index 1 is Fake
        else:
            return probs[0] # Index 0 is Fake

# ==========================================
# 2. Audio Stream (Spectral Forensics)
# ==========================================
class AudioStream:
    def __init__(self, model_path='models/audio_deepfake.onnx'):
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        try:
            self.session = ort.InferenceSession(model_path, sess_opts)
            self.has_model = True
            print("   [+] Audio Model Loaded")
        except:
            print("   [!] Audio model not found. Skipping audio.")
            self.has_model = False
            return

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.target_sr = 16000 

    def predict(self, audio_path):
        if not self.has_model: return 0.0
        
        try:
            # Librosa loads as float32 by default
            speech, sr = librosa.load(audio_path, sr=self.target_sr)
        except Exception as e:
            print(f"   [!] Audio load error: {e}")
            return 0.0 

        # Volume Check
        max_amp = np.max(np.abs(speech))
        if max_amp < 0.01: return 0.0

        # Analyze first 10 seconds
        max_len = 16000 * 100
        if len(speech) > max_len:
            speech = speech[:max_len]
        
        input_tensor = speech[np.newaxis, :].astype(np.float32)
        
        try:
            outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
            logits = outputs[0][0]
            
            # --- FIX: TEMPERATURE SCALING ---
            # We divide logits by 2.5 to soften the output.
            # T = 1.0 (Standard, Extremes)
            # T = 2.5 (Softer, Nuanced)
            temperature = 2.5
            scaled_logits = logits / temperature
            
            exp_logits = np.exp(scaled_logits - np.max(scaled_logits))
            probs = exp_logits / np.sum(exp_logits)
            
            if AUDIO_FAKE_IS_INDEX_0:
                return probs[0]
            else:
                return probs[1]
                
        except Exception as e:
            print(f"   [!] Audio Inference Error: {e}")
            return 0.0

# ==========================================
# 3. Face Detector
# ==========================================
class FaceDetector:
    def __init__(self):
        self.mp_face = mp.solutions.face_detection
        # static_image_mode=False is CRUCIAL for video speed
        self.detector = self.mp_face.FaceDetection(
            model_selection=1, 
            min_detection_confidence=0.5
        )

    def detect(self, frame):
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb_frame)

        if not results.detections:
            return None

        # Always take the most confident face
        best = max(results.detections, key=lambda x: x.score[0])
        b = best.location_data.relative_bounding_box
        
        # INCREASE PADDING (Change 0.1 to 0.2 if accuracy is still low)
        padding = 0.15 
        
        x1 = int((b.xmin - (b.width * padding)) * w)
        y1 = int((b.ymin - (b.height * padding)) * h)
        x2 = int((b.xmin + b.width + (b.width * padding)) * w)
        y2 = int((b.ymin + b.height + (b.height * padding)) * h)

        # Safety Clamping (Prevents crashes at frame edges)
        return (max(0, x1), max(0, y1), min(w, x2), min(h, y2))

# ==========================================
# 4. MAIN FUSION ENGINE
# ==========================================
def run_dual_stream(video_path):
    print("\n" + "="*50)
    print(" 🕵️  DUAL-STREAM FORENSIC SCANNER INITIALIZED")
    print("="*50)
    print(f" Target: {video_path}")
    
    # --- PHASE 1: AUDIO ANALYSIS ---
    print("\n[PHASE 1] Analyzing Audio Spectrum...")
    temp_audio = "temp_scan_audio.wav"
    audio_score = 0.0
    has_audio = False
    
    try:
        # Extract Audio
        video_clip = VideoFileClip(video_path)
        if video_clip.audio is not None:
            video_clip.audio.write_audiofile(temp_audio, logger=None)
            has_audio = True
            
            # Analyze
            audio_engine = AudioStream()
            audio_score = audio_engine.predict(temp_audio)
            
            # Cleanup
            video_clip.close()
            if os.path.exists(temp_audio): os.remove(temp_audio)
            
            # Report
            label = "FAKE" if audio_score > 0.5 else "REAL"
            print(f" >> Audio Verdict: {label} (Confidence: {audio_score:.1%})")
        else:
            print(" >> No audio track found. Skipping audio modality.")
            
    except Exception as e:
        print(f" >> Audio Error: {e}")

    # --- PHASE 2: VISUAL ANALYSIS ---
    print("\n[PHASE 2] Analyzing Visual Spatial-Temporal Features...")
    print(" (Press 'q' to stop scanning early)")
    
    video_engine = VideoStream()
    face_engine = FaceDetector()
    cap = cv2.VideoCapture(video_path)
    
    video_scores = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1
        
        # Skip frames for speed (Analyze 1 in 5)
        # if frame_count % 5 != 0: continue
        
        box = face_engine.detect(frame)
        if box:
            x1, y1, x2, y2 = box
            # Context Margin (Crucial for ViT)
            x1=max(0,x1-50); y1=max(0,y1-50); x2=min(frame.shape[1],x2+50); y2=min(frame.shape[0],y2+50)
            
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                score = video_engine.predict(crop)
                video_scores.append(score)
                
                # Live UI
                is_fake = score > GLOBAL_THRESHOLD
                color = (0, 0, 255) if is_fake else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{score:.0%}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.imshow('Dual-Stream Scanner', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    
    # --- PHASE 3: FUSION VERDICT ---
    avg_video_score = sum(video_scores) / len(video_scores) if video_scores else 0.0
    
    # Dynamic Weighting
    # If no audio existed, Video is 100% of the score
    if not has_audio:
        final_score = avg_video_score
        used_weights = "Video(100%)"
    else:
        # Standard Fusion
        final_score = (avg_video_score * WEIGHT_VIDEO) + (audio_score * WEIGHT_AUDIO)
        used_weights = f"Video({WEIGHT_VIDEO*100}%) + Audio({WEIGHT_AUDIO*100}%)"

    verdict = "DEEPFAKE DETECTED" if final_score > GLOBAL_THRESHOLD else "GENUINE VIDEO"
    
    print("\n" + "#"*60)
    print(f"{'FINAL FORENSIC REPORT':^60}")
    print("#"*60)
    print(f" Video Score:  {avg_video_score:.1%} (Avg over {len(video_scores)} frames)")
    print(f" Audio Score:  {audio_score:.1%} ({'Analyzed' if has_audio else 'N/A'})")
    print(f" Fusion Logic: {used_weights}")
    print("-" * 60)
    print(f" AGGREGATE SCORE: {final_score:.1%}")
    print(f" FINAL VERDICT:   {verdict}")
    print("#"*60 + "\n")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_dual_stream(sys.argv[1])
    else:
        print("Usage: python dual_stream_test.py video.mp4")