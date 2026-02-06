import torch
import torch.nn as nn
from enhancement_model import EnhancementNet
from data_loader import load_image_pair

device = "cpu"
model = EnhancementNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
loss_fn = nn.L1Loss()

for epoch in range(30):
    total_loss = 0
    for i in range(1000):   # use full dataset later
        inp, tgt = load_image_pair(i)

        inp = torch.tensor(inp).permute(2,0,1).unsqueeze(0).float()
        tgt = torch.tensor(tgt).permute(2,0,1).unsqueeze(0).float()

        pred = model(inp)
        loss = loss_fn(pred, tgt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} | Loss: {total_loss/1000:.4f}")

torch.save(model.state_dict(), "enhancer.pth")
