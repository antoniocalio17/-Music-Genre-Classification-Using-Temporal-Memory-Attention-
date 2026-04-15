import torch
import torch.nn as nn
import torchvision.models as models

class ResNet18AudioBackbone(nn.Module):
    def __init__(self, in_channels=1, num_mel_bins=128, use_pretrained=True):
        super().__init__()
        
        # Output feature dimension from the backbone
        self.out_channels = 512
        self.num_mel_bins = num_mel_bins
        resnet = models.resnet18(pretrained=use_pretrained)
        
        # Modify the first conv layer to accept single-channel (grayscale) input
        # Original ResNet first layer: Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.first_conv = nn.Conv2d(
            in_channels=in_channels,  # 1 channel for spectrograms
            out_channels=64,
            kernel_size=(1, 1),
            stride=1,
            padding=1,
            bias=False
        )
        
        # If we're using pretrained weights, adapt the weights for single channel input
        if use_pretrained:
            # Sum the weights across RGB channels and keep the same dimensions
            self.first_conv.weight.data = torch.sum(
                resnet.conv1.weight.data, dim=1, keepdim=True
            )
        
        # Use the rest of ResNet18 layers
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        # inside of the layer there is the skip connection
        self.layer1 = resnet.layer1  # 64 channels
        self.layer2 = resnet.layer2  # 128 channels
        self.layer3 = resnet.layer3  # 256 channels
        self.layer4 = resnet.layer4  # 512 channels
        
        # Remove the average pooling and fully connected layer
        # We keep only the feature extractor (backbone)
        
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x: Input tensor of shape (batch_size, 1, num_mel_bins, time_steps)
        
        Returns:
            Feature maps of shape (batch_size, 512, time_steps//32, num_mel_bins//32)
        """
        # Ensure we're only using the mel bins if input contains more features
        if x.shape[2] > self.num_mel_bins:
            x = x[:, :, :self.num_mel_bins, :]
            
        # Apply the ResNet18 layers
        x = self.first_conv(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        return x