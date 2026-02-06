import torch
from enhancement_model import EnhancementNet
from detector import detect_objects
from data_loader import load_image_pair

device = "cpu"

# Load enhancement model
enhancer = EnhancementNet().to(device)
enhancer.load_state_dict(torch.load("enhancer.pth", map_location=device))
enhancer.eval()

# Load input image (only input, ignore target here)
input_img, _ = load_image_pair(1)

image = (
    torch.tensor(input_img)
    .permute(2, 0, 1)
    .unsqueeze(0)
    .float()
    .to(device)
)

# Enhance image
with torch.no_grad():
    enhanced = enhancer(image)

# Convert enhanced image for detector
enhanced_np = (
    enhanced.squeeze(0)
    .permute(1, 2, 0)
    .cpu()
    .numpy()
)

# Detect objects
detections = detect_objects(enhanced_np)

# Print text results
print("🔍 Detection Results:")
if len(detections) == 0:
    print("No underwater objects detected.")
else:
    for label, conf in detections:
        if label == "fish":
            print(f"🐟 Fish detected with confidence {conf:.2f}")
        else:
            print(f"🪨 Other underwater object detected (confidence {conf:.2f})")
