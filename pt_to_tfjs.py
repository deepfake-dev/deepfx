import torch
import torch.nn as nn
import torchvision.models as models
import tensorflow as tf
import nobuco
from nobuco import ChannelOrder, pytorch_to_keras
import shutil
import os

# ==========================================
# 1. DEFINE ARCHITECTURE (Must match yours exactly)
# ==========================================
class DeepFakeDetectorONNX(nn.Module):
    def __init__(self, num_classes=2):
        super(DeepFakeDetectorONNX, self).__init__()
        # Backbone: ResNext50
        resnext = models.resnext50_32x4d(pretrained=False)
        self.backbone = nn.Sequential(*list(resnext.children())[:-2])
        
        # LSTM and Head
        self.lstm = nn.LSTM(2048, 2048, 1, batch_first=True, bias=True)
        self.relu = nn.LeakyReLU()
        self.dp = nn.Dropout(0.4)
        self.classifier = nn.Linear(2048, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        # x shape: [Batch, Sequence, C, H, W]
        # Note: Nobuco handles shape tracing, but we keep logic standard
        batch, seq, c, h, w = x.shape
        
        # Collapse Batch and Seq for the CNN
        x = x.view(batch * seq, c, h, w)
        x = self.backbone(x)
        x = self.avgpool(x)
        
        # Reshape for LSTM: [Batch, Seq, Features]
        x = x.view(batch, seq, 2048)
        
        # LSTM
        # output is (batch, seq, hidden), (hn, cn) are the states
        output, (hn, cn) = self.lstm(x)
        
        # Get last hidden state
        # Note: 'hn' shape is (num_layers, batch, hidden_size) -> (1, batch, 2048)
        final_feat = hn[-1] 
        
        logits = self.classifier(self.dp(final_feat))
        return logits

# ==========================================
# 2. LOAD WEIGHTS
# ==========================================
print("Loading PyTorch model...")
model = DeepFakeDetectorONNX()
state_dict = torch.load("models/model_87_acc_20_frames_final_data.pt", map_location="cpu")

# Fix Keys (as you did before)
new_state_dict = {}
for k, v in state_dict.items():
    if k.startswith("model."):
        new_key = k.replace("model.", "backbone.")
    elif k.startswith("linear1."):
        new_key = k.replace("linear1.", "classifier.")
    else:
        new_key = k
    new_state_dict[new_key] = v

model.load_state_dict(new_state_dict, strict=False)
model.eval()

# ==========================================
# 3. CONVERT TO KERAS (via Nobuco)
# ==========================================
print("Converting to Keras...")

# Dummy input: [Batch, Seq, C, H, W]
# TFJS usually expects channel LAST for images, but PyTorch is channel FIRST.
# Nobuco handles this if we specify inputs_channel_order.
dummy_input = torch.randn(1, 20, 3, 112, 112)

keras_model = nobuco.pytorch_to_keras(
    model,
    args=[dummy_input],
    inputs_channel_order=ChannelOrder.TENSORFLOW, # Expect inputs as (B, S, H, W, C) in JS
    outputs_channel_order=ChannelOrder.TENSORFLOW,
    save_trace_html=True # Generates a debug report
)

print("✅ Keras conversion successful!")

# ==========================================
# 4. EXPORT TO TF.JS
# ==========================================
output_dir = "tfjs_model"
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)

import tensorflowjs as tfjs

print("Exporting to TensorFlow.js Graph Model...")

# We save as a Graph Model (faster inference, no training support needed)
tfjs.converters.save_keras_model(
    keras_model, 
    output_dir,
    quantization_dtype_map=None # Set to 'uint8' to compress model size by 4x (optional)
)

print(f"✅ Success! Model saved to '{output_dir}/'")
print("Files generated: model.json + binary shards")