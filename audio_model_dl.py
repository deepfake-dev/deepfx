import os
from optimum.onnxruntime import ORTModelForAudioClassification
from transformers import AutoFeatureExtractor
from onnxruntime.quantization import quantize_dynamic, QuantType

# Settings
model_id = "MelodyMachine/Deepfake-audio-detection-V2"
temp_dir = "audio_export_temp"
final_model_name = "audio_deepfake.onnx"

print(f"1. Downloading model: {model_id}...")

try:
    # Load and Export
    model = ORTModelForAudioClassification.from_pretrained(model_id, export=True)
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
    
    # Print Mapping
    print("\n[IMPORTANT] LABEL MAPPING:")
    print(model.config.id2label)
    print("----------------------------\n")
    
    # Save raw model
    model.save_pretrained(temp_dir)
    feature_extractor.save_pretrained(temp_dir)

    print(f"2. Compressing to Int8 (Safe Mode)...")
    input_path = os.path.join(temp_dir, "model.onnx")
    
    # --- THE FIX IS HERE ---
    # We only quantize 'MatMul' (Matrix Multiplication) and 'Gemm'.
    # We SKIP 'Conv' (Convolution) to avoid the "Initializer" error.
    quantize_dynamic(
        model_input=input_path,
        model_output=final_model_name,
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=['MatMul', 'Gemm'] 
    )

    print(f"\nSUCCESS! Created: {final_model_name}")
    print(f"Size: {os.path.getsize(final_model_name) / (1024*1024):.2f} MB")

except Exception as e:
    print(f"\nERROR: {e}")