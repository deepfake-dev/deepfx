
import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class DeepFakeDetector(nn.Module):
    def __init__(self, num_classes=2, latent_dim=2048, lstm_layers=1, hidden_dim=2048, bidirectional=False):
        super(DeepFakeDetector, self).__init__()
        model = models.resnext50_32x4d(weights=None)
        self.model = nn.Sequential(*list(model.children())[:-2])
        self.lstm = nn.LSTM(latent_dim, hidden_dim, lstm_layers, bidirectional)
        self.relu = nn.LeakyReLU()
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(2048, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        batch_size, seq_length, c, h, w = x.shape
        x = x.view(batch_size * seq_length, c, h, w)
        fmap = self.model(x)
        x = self.avgpool(fmap)
        x = x.view(batch_size, seq_length, 2048)
        x_lstm, _ = self.lstm(x, None)
        return fmap, self.dp(self.linear1(x_lstm[:, -1, :]))

class ONNXFriendlyModel(nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.model = original_model

    def forward(self, x):
        # Run original model
        # This handles the "_, outputs = model(frames)" part!
        unused_hidden_state, logits = self.model(x)
        
        # Apply Softmax right here in the model
        # Now the output is [0.10, 0.90] (Probabilities) instead of [-2.5, 4.2] (Logits)
        probs = F.softmax(logits, dim=1)
        
        return probs

model = DeepFakeDetector(2)
model.load_state_dict(torch.load("models/model_87_acc_20_frames_final_data.pt", map_location=torch.device('cpu')))
model.eval()

export_model = ONNXFriendlyModel(model)

dummy_input = torch.randn(1, 20, 3, 112, 112)

torch.onnx.export(
    export_model,
    dummy_input,
    "deepfake_temporal_20_nondynamo.onnx",
    export_params=True,
    opset_version=16,
    do_constant_folding=True,
    input_names=["input_seq"],
    output_names=["output"],
    dynamo=False
)
