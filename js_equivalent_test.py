import cv2
import numpy as np
import onnxruntime as ort
import argparse
import sys

# --- CONFIGURATION ---
MODEL_PATH = "deepfake_temporal_20_nondynamo.onnx" # Update if needed
IMG_SIZE = 112
SEQ_LENGTH = 20
STRIDE = 4

# ImageNet Constants
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess_frame(frame):
    """
    Matches JS: Resize -> RGB -> Normalize -> CHW Layout
    """
    # 1. Resize
    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    
    # 2. BGR to RGB (OpenCV loads as BGR)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 3. Normalize (0-1) and Apply Mean/Std
    frame = frame.astype(np.float32) / 255.0
    frame = (frame - MEAN) / STD
    
    # 4. Transpose from [H, W, C] to [C, H, W]
    frame = frame.transpose(2, 0, 1)
    
    return frame

def softmax(logits):
    e_x = np.exp(logits - np.max(logits))
    return e_x / e_x.sum()

def main(video_path):
    # 1. Load ONNX Model
    try:
        # Match JS settings loosely for consistency
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        
        session = ort.InferenceSession(MODEL_PATH, sess_options)
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        print(f"✅ Model loaded: {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    # 2. Open Video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return

    frame_buffer = []
    frames_since_run = 0
    current_label = "Initializing..."
    current_conf = 0.0
    current_color = (255, 255, 255) # White

    print("▶️ Starting Inference Loop... (Press 'q' to quit)")

    while True:
        ret, original_frame = cap.read()
        if not ret:
            break

        # 3. Preprocess
        processed_frame = preprocess_frame(original_frame)
        frame_buffer.append(processed_frame)

        # Maintain sliding window size
        if len(frame_buffer) > SEQ_LENGTH:
            frame_buffer.pop(0)

        # 4. Run Inference (Stride Logic)
        frames_since_run += 1
        if len(frame_buffer) == SEQ_LENGTH and frames_since_run >= STRIDE:
            frames_since_run = 0
            
            # Stack frames: [1, 16, 3, 224, 224]
            input_tensor = np.array(frame_buffer, dtype=np.float32)
            input_tensor = np.expand_dims(input_tensor, axis=0) # Add batch dim

            # Run Session
            logits = session.run([output_name], {input_name: input_tensor})[0][0]
            
            # 5. Interpret Results
            probs = softmax(logits)
            real_score = probs[0]
            fake_score = probs[1]
            
            if fake_score > 0.5:
                current_label = "FAKE"
                current_conf = fake_score * 100
                current_color = (0, 0, 255) # Red (BGR)
            else:
                current_label = "REAL"
                current_conf = real_score * 100
                current_color = (0, 255, 0) # Green (BGR)
            
            print(f"Frame {int(cap.get(cv2.CAP_PROP_POS_FRAMES))}: {current_label} ({current_conf:.1f}%) | Real: {real_score:.3f} Fake: {fake_score:.3f}")

        # 6. Draw UI on Frame
        # Resize original frame for easier viewing if 4k
        display_frame = cv2.resize(original_frame, (1280, 720))
        
        # Draw Box
        cv2.rectangle(display_frame, (20, 20), (350, 100), (0, 0, 0), -1)
        cv2.putText(display_frame, f"{current_label}: {current_conf:.1f}%", (30, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, current_color, 3)

        cv2.imshow('DeepFake Detector Python Test', display_frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_model.py <path_to_video.mp4>")
    else:
        main(sys.argv[1])