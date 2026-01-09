import onnx

model = onnx.load("deepfake_temporal_20_nondynamo.onnx")
ops = set(node.op_type for node in model.graph.node)
print(ops)