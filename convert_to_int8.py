import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

model_fp32 = 'model.onnx'       # Your current big 350MB file
model_int8 = 'deepfake_int8.onnx'  # The new small file name

print(f"Quantizing {model_fp32}...")

# Dynamic Quantization is safer for compatibility than Static
quantize_dynamic(
    model_input=model_fp32,
    model_output=model_int8,
    weight_type=QuantType.QUInt8  # Convert weights to Unsigned Int8
)

print(f"Success! Model saved as {model_int8}")