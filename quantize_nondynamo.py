from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    model_input="deepfake_temporal_20_nondynamo.onnx",
    model_output="deepfake_temporal_20_nondynamo_int8_op.onnx",
    weight_type=QuantType.QInt8,
    per_channel=False,
    reduce_range=True,
)