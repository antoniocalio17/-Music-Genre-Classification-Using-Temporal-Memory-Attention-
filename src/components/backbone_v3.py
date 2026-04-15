import torch
import torch.nn as nn
from torchvision.models import resnet18

class OptimizedMelBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.out_channels = 512
        
        # Stage 1: Frequency-focused processing
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(7, 3), padding=(3, 1)),  # Vertical emphasis
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((4, 2))  # (64, 32, T/2)
        )
        
        # Stage 2: Multi-scale temporal modeling
        self.multiscale = nn.ModuleList([
            nn.Sequential(  # Branch 1: Local patterns
                nn.Conv2d(64, 128, 3, padding=1, dilation=1),
                nn.BatchNorm2d(128),
                nn.ReLU()
            ),
            nn.Sequential(  # Branch 2: Long-range dependencies
                nn.Conv2d(64, 128, 3, padding=2, dilation=2),
                nn.BatchNorm2d(128),
                nn.ReLU()
            )
        ])
        
        # Stage 3: Channel attention + Efficient convs
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(256, 256//16, 1),
            nn.ReLU(),
            nn.Conv2d(256//16, 256, 1),
            nn.Sigmoid()
        )
        
        self.depthwise = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1, groups=256),  # Depthwise
            nn.Conv2d(512, 512, 1),  # Pointwise
            nn.BatchNorm2d(512),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv1(x)  # (64, 32, T/2)

        branch1 = self.multiscale[0](x)
        branch2 = self.multiscale[1](x)
        x = torch.cat([branch1, branch2], dim=1)  # (256, 32, T/2)
        
        # Attention weighting
        weights = self.attention(x)
        x = x * weights
        
        # Final processing
        return self.depthwise(x)
 