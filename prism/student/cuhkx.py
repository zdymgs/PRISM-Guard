"""CUHK-X student: six frozen video features and one motion vector per clip."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .common import predict, seed_everything, smoothed_cross_entropy


class Student(nn.Module):
    def __init__(self, motion_dim, crops=6, video_dim=768, width=256, classes=40):
        super().__init__()
        self.video = nn.Sequential(nn.LayerNorm(video_dim), nn.Linear(video_dim, width))
        self.crop = nn.Parameter(torch.zeros(crops, width))
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, 0.3, batch_first=True, norm_first=True)
        self.fusion = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.motion = nn.Sequential(nn.LayerNorm(motion_dim), nn.Linear(motion_dim, width), nn.GELU(), nn.Dropout(0.3))
        self.classifier = nn.Sequential(nn.LayerNorm(2 * width), nn.Dropout(0.3), nn.Linear(2 * width, classes))

    def forward(self, video, motion):
        tokens = self.fusion(self.video(video) + self.crop)
        return self.classifier(torch.cat([tokens.mean(1), self.motion(motion)], 1))


def train(video, motion, rows, labels, test_rows, seed, epochs=60, batch=64, device="cuda"):
    """Train on ``rows`` with ``labels`` and return the single-clip probabilities of ``test_rows``.

    The motion vector is normalized with the training clips of this run only.
    """
    seed_everything(seed)
    mean, std = motion[rows].mean(0), motion[rows].std(0) + 1e-6
    motion = ((motion - mean) / std / np.sqrt(motion.shape[1])).astype(np.float32)
    inputs = [torch.as_tensor(video, dtype=torch.float32), torch.as_tensor(motion)]
    x, m = (a[rows].to(device) for a in inputs)
    y = torch.as_tensor(labels, dtype=torch.long, device=device)

    net = Student(motion.shape[1], video.shape[1], video.shape[2]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        net.train()
        order = torch.as_tensor(np.random.permutation(len(rows)), device=device)
        for part in order.split(batch):
            noisy = x[part] + 0.05 * x[part].std() * torch.randn_like(x[part])
            loss = smoothed_cross_entropy(net(noisy, m[part]), y[part])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
    return net, predict(net, inputs, test_rows, device)
