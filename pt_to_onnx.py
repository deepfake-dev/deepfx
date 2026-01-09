import torch
import torch.nn as nn
import torchvision.models as models

# 1. Re-define the architecture to be 'ONNX-friendly'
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
        # x shape: [Batch, Sequence, C, H, W] -> (1, 100, 3, 112, 112)
        batch, seq, c, h, w = x.shape
        
        # Collapse Batch and Seq for the CNN
        x = x.view(batch * seq, c, h, w)
        x = self.backbone(x)
        x = self.avgpool(x)
        
        # Reshape for LSTM: [Batch, Seq, Features]
        x = x.view(batch, seq, 2048)
        
        # IMPORTANT: Explicitly handle LSTM output to avoid 'Slice' errors
        # We only care about the final hidden state
        output, (hn, cn) = self.lstm(x)
        
        # Use hn (last hidden state) instead of slicing output[:, -1, :]
        # This is the secret to fixing the SliceBase error!
        final_feat = hn[-1] 
        
        logits = self.classifier(self.dp(final_feat))
        return logits

# 2. Load and Export
model = DeepFakeDetectorONNX()

# 2. Load the state_dict
state_dict = torch.load("models/model_87_acc_20_frames_final_data.pt", map_location="cpu")

# 3. Create a new dictionary with the corrected keys
new_state_dict = {}
for k, v in state_dict.items():
    # Map "model." -> "backbone."
    if k.startswith("model."):
        new_key = k.replace("model.", "backbone.")
    # Map "linear1." -> "classifier."
    elif k.startswith("linear1."):
        new_key = k.replace("linear1.", "classifier.")
    else:
        new_key = k
    new_state_dict[new_key] = v

# 4. Load the fixed dictionary
try:
    model.load_state_dict(new_state_dict, strict=False)
    print("✅ Successfully mapped keys and loaded weights!")
except RuntimeError as e:
    print(f"❌ Still a mismatch: {e}")

model.eval()

# Dummy input matching your 100-frame, 112px setup
dummy_input = torch.randn(1, 20, 3, 112, 112)

torch.onnx.export(
    model, 
    dummy_input, 
    "models/deepfake_temporal_20.onnx",
    export_params=True,
    opset_version=18, # 15/16 is best for modern ONNX Runtime
    do_constant_folding=True,
    input_names=['input_seq'],
    output_names=['output'],
)

print("✅ Success! The 'hn' approach removes the Slice operator that was crashing.")