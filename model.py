# The CNN model used in this project.
# It is kept small on purpose, our dataset has only 512 samples
# and we are training on a CPU, so a big model is not needed.

import torch.nn as nn


class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        # block 1: takes the 64 x 64 input, makes 16 feature maps, then halves the size
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # block 2: 16 to 32 feature maps, size halves again
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # block 3: 32 to 64 feature maps, size halves again
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # average the whole feature map down to one number per map
        self.pool = nn.AdaptiveAvgPool2d(1)

        # final layer: 64 numbers in, 4 activities out
        self.fc = nn.Linear(64, 4)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)  # flatten
        x = self.fc(x)
        return x
