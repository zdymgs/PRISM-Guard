"""MM-Fit student: 3D pose and four IMU devices in a 5 s window."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .common import predict, seed_everything, smoothed_cross_entropy


class Student(nn.Module):
    def __init__(self, width=128, classes=11):
        super().__init__()

        def block(channels, out, kernel, stride):
            return nn.Sequential(nn.Conv1d(channels, out, kernel, stride, kernel // 2), nn.BatchNorm1d(out), nn.GELU())

        self.pose = nn.Sequential(block(52, width, 5, 1), block(width, width, 5, 1), block(width, width, 5, 1))
        self.imu = nn.Sequential(block(28, width, 7, 2), block(width, width, 5, 2), block(width, width, 5, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(2 * width, width), nn.GELU(), nn.Dropout(0.3), nn.Linear(width, classes))

    def forward(self, pose, pose_mask, imu, imu_mask):
        """pose [B,30,51], pose_mask [B,30], imu [B,100,24], imu_mask [B,4 devices]."""
        frame = pose_mask[..., None]
        pose = self.pose(torch.cat([pose * frame, frame], -1).transpose(1, 2)).mean(-1)
        channel = imu_mask.repeat_interleave(6, 1)[:, None]
        device = imu_mask[:, None].expand(-1, imu.shape[1], -1)
        imu = self.imu(torch.cat([imu * channel, device], -1).transpose(1, 2)).mean(-1)
        return self.classifier(torch.cat([pose, imu], 1))


def prepare(pose, pose_mask, imu, imu_mask, labeled):
    """Standardize the IMU channels on labeled windows."""
    flat = imu[labeled].reshape(-1, imu.shape[-1])
    imu = (imu - flat.mean(0)) / (flat.std(0) + 1e-6)
    arrays = pose.reshape(len(pose), 30, 51), pose_mask, imu, imu_mask
    return [torch.as_tensor(a, dtype=torch.float32) for a in arrays]


def train(inputs, rows, labels, test_rows, seed, epochs=30, batch=256, device="cuda"):
    """Train on ``rows`` with ``labels`` and return the single-window probabilities of ``test_rows``."""
    seed_everything(seed)
    pose, pose_mask, imu, imu_mask = inputs
    y = torch.as_tensor(labels, dtype=torch.long)
    net = Student().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for _ in range(epochs):
        net.train()
        order = np.random.permutation(len(rows))
        for i in range(0, len(order), batch):
            part = order[i:i + batch]
            b = rows[part]
            frames, devices = pose_mask[b].clone(), imu_mask[b].clone()
            drop = torch.rand(len(b))  # modality dropout: hide the pose or the IMU, never both
            frames[drop < 0.15] = 0
            devices[(drop > 0.15) & (drop < 0.3)] = 0
            logits = net(*(a.to(device) for a in (pose[b], frames, imu[b], devices)))
            loss = smoothed_cross_entropy(logits, y[part].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
    return net, predict(net, inputs, test_rows, device)
