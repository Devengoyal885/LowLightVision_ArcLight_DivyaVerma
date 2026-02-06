import torch
import lpips
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

lpips_fn = lpips.LPIPS(net="alex")

def compute_metrics(pred, gt):
    pred = pred.permute(1,2,0).numpy()
    gt = gt.permute(1,2,0).numpy()

    psnr = peak_signal_noise_ratio(gt, pred, data_range=1)
    ssim = structural_similarity(gt, pred, channel_axis=2, data_range=1)

    lp = lpips_fn(
        torch.tensor(pred).permute(2,0,1).unsqueeze(0),
        torch.tensor(gt).permute(2,0,1).unsqueeze(0)
    )

    return psnr, ssim, lp.item()
