import torch
import timm

print("Loading timm efficientnet_b0...", flush=True)
model = timm.create_model('efficientnet_b0', pretrained=True, features_only=True)
model.eval()

img = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    features_list = model(img)
    features = features_list[-1]  # The final feature map before pooling

print("Features shape from timm:", features.shape, flush=True)
print("Flattened shape:", features.view(-1).shape, flush=True)

# Expecting [1, 1280, 7, 7] and flattened 62720
