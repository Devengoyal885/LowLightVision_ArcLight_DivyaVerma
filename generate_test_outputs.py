import os
import cv2
import torch
from enhancement_model import EnhancementNet

device = "cpu"
model = EnhancementNet().to(device)
model.load_state_dict(torch.load("enhancer.pth", map_location=device))
model.eval()

INPUT_DIR = "test/inputs"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for name in sorted(os.listdir(INPUT_DIR)):
    img = cv2.imread(os.path.join(INPUT_DIR, name))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256)) / 255.0

    inp = torch.tensor(img).permute(2,0,1).unsqueeze(0).float()

    with torch.no_grad():
        out = model(inp).squeeze(0).permute(1,2,0).numpy()

    out = (out * 255).clip(0,255).astype("uint8")
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    cv2.imwrite(os.path.join(OUTPUT_DIR, name), out)
