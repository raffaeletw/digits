import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()

        # Block 1: Input (3, 64, 64) -> Output (16, 32, 32)
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),  # Professional touch: Stabilizes training
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Block 2: Input (16, 32, 32) -> Output (32, 16, 16)
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # Block 3: Input (32, 16, 16) -> Output (64, 8, 8)
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # The Mathematical "Bottle Neck"
        # We have 64 feature maps, each 8x8 pixels.
        # Total neurons = 64 * 8 * 8 = 4096
        self.flatten_size = 64 * 8 * 8

        self.classifier = nn.Linear(self.flatten_size, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        # Flatten: (Batch_Size, 64, 8, 8) -> (Batch_Size, 4096)
        x = x.view(x.size(0), -1)

        x = self.classifier(x)
        return x