import torch
import torch.nn as nn
import torch.optim as optim


class CNN(nn.Module):
    def __init__(self, device=None):
        super().__init__()
        self.device = "cpu" if device is None else device 
        self.conv = nn.Sequential(
            # 3x128x128
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1,
                device=self.device
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            # (128 // 2) x (128 // 2) -> 64x64x1 
            
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1,
                device=self.device
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            # (64 // 2) x (64 // 2) -> 32x32x1 

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1,
                device=self.device
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
            # -> 16x16x1
        )

        self.linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                in_features=128 * 16 * 16, 
                out_features=128,
                device=self.device
                ),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(
                in_features=128,
                out_features=1
            )
        )

    def forward(self, x):
        x = self.conv(x)
        return self.linear(x)
