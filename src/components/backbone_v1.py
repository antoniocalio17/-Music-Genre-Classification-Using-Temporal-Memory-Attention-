import torch.nn as nn

class ClassificationBackbone(nn.Module):
    def __init__(self, chroma):
        super().__init__()
        self.out_channels = 512
        self.chroma = chroma
        
        # The key modification: First trim the input to only include mel spectrogram
        # Mel has 128 features, chroma has 12 features (total 140)
        self.conv_layers = nn.Sequential(
            # Input: (1, 140, time) -> Only use first 128 frequency bins (mel-spectrogram part)
            nn.Conv2d(1, 64, kernel_size=(3, 3), padding=1),  # (64, 64, time/2)
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # (64, 32, time/4)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # (128, 32, time/4) 
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # (128, 16, time/8)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),  # (256, 16, time/8)
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),  # (256, 8, time/16)
            nn.Conv2d(256, 512, kernel_size=3, padding=1),  # (512, 8, time/16)
            nn.BatchNorm2d(512),
            nn.ReLU()
        )
    
    def forward(self, x):
        # Extract only the mel-spectrogram part (first 128 frequency bins)
        # Input shape: (batch, 1, 140, time) -> Extract (batch, 1, 128, time)
        if not self.chroma:
            x = x[:, :, :128, :]
        return self.conv_layers(x)