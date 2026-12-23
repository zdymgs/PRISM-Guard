"""MMAct student: one frozen video feature, 2D pose and phone/watch IMU per interval."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .common import predict, seed_everything, smoothed_cross_entropy


class Student(nn.Module):
    def __init__(self, video_dim=512, pose_dim=51, imu_dim=9, width=128, classes=37):
        super().__init__()

        def temporal(channels):
            return nn.Sequential(
                nn.Conv1d(channels, width, 5, padding=2), nn.BatchNorm1d(width), nn.GELU(),
                nn.Conv1d(width, width, 5, padding=2, stride=2), nn.BatchNorm1d(width), nn.GELU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten())

        self.video = nn.Sequential(nn.Linear(video_dim, width), nn.GELU(), nn.Dropout(0.3))
        self.pose, self.imu = temporal(pose_dim), temporal(imu_dim)
        self.classifier = nn.Sequential(
            nn.Linear(3 * width, width), nn.GELU(), nn.Dropout(0.3), nn.Linear(width, classes))

    def forward(self, video, pose, imu, keep=None):
        parts = [self.video(video), self.pose(pose.transpose(1, 2)), self.imu(imu.transpose(1, 2))]
        if keep is not None:  # modality dropout during training
            parts = [x * keep[:, k:k + 1] for k, x in enumerate(parts)]
        return self.classifier(torch.cat(parts, 1))


def prepare(video, pose, pose_mask, imu, imu_mask, labeled):
    """Center and scale the pose, flatten time, standardize video and IMU on labeled intervals."""
    n = len(video)
    pose, mask = np.nan_to_num(pose)[..., :2], pose_mask[..., None].astype(np.float32)
    joints = np.maximum(mask.sum(3, keepdims=True), 1)
    center = (pose * mask).sum(3, keepdims=True) / joints
    scale = np.sqrt((((pose - center) ** 2) * mask).sum((3, 4), keepdims=True) / joints) + 1e-3
    pose = np.concatenate([(pose - center) / scale * mask, mask], -1).reshape(n, 32, 51)
    imu = (np.nan_to_num(imu) * imu_mask).reshape(n, 128, 9).astype(np.float32)
    imu = (imu - imu[labeled].mean((0, 1))) / (imu[labeled].std((0, 1)) + 1e-6)
    video = np.nan_to_num(video.astype(np.float32))
    video = (video - video[labeled].mean(0)) / (video[labeled].std(0) + 1e-6)
    return [torch.as_tensor(a, dtype=torch.float32) for a in (video, pose, imu)]


def train(inputs, rows, labels, test_rows, seed, epochs=40, batch=128, device="cuda"):
    """Train on ``rows`` with ``labels`` and return the single-clip probabilities of ``test_rows``."""
    seed_everything(seed)
    x = [a[rows].to(device) for a in inputs]
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    net = Student().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    steps = epochs * (len(rows) // batch + 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    for _ in range(epochs):
        net.train()
        for part in torch.as_tensor(np.random.permutation(len(rows)), device=device).split(batch):
            keep = (torch.rand(len(part), 3, device=device) > 0.2).float()
            loss = smoothed_cross_entropy(net(*(a[part] for a in x), keep), y[part])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return net, predict(net, inputs, test_rows, device)
