import os
import sys
from onnxruntime.quantization import quantize_dynamic, QuantType

# Paths
temp_dir = "audio_export_temp"
input_path = os.path.join(temp_dir, "model.onnx")
final_model_name = "audio_deepfake.onnx"

# 1. Check if the raw model exists
if not os.path.exists(input_path):
    print(f"Error: Could not find {input_path}")
    print("You might need to run the full downloader script again.")
    sys.exit(1)

print(f"Found raw model at: {input_path}")
print("Retry: Compressing to Int8 (Safe Mode)...")

try:
    # --- THE FIX ---
    # We restrict quantization to Matrix Multiplications (MatMul/Gemm).
    # This skips the Convolution layers that caused the crash.
    quantize_dynamic(
        model_input=input_path,
        model_output=final_model_name,
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=['MatMul', 'Gemm'] 
    )

    print(f"\nSUCCESS! Created: {final_model_name}")
    print(f"Size: {os.path.getsize(final_model_name) / (1024*1024):.2f} MB")
    print("Now you can run 'python dual_stream_test.py'")

except Exception as e:
    print(f"\nERROR: {e}")