import torch
import torch.nn as nn
import torchvision.models as models

class DualResNetAudioBackbone(nn.Module):
    def __init__(self, in_channels=1, num_mel_bins=128, num_chroma_bins=12, use_pretrained=True):
        super().__init__()
        
        # Output feature dimension from each backbone
        self.out_channels = 512
        self.num_mel_bins = num_mel_bins
        self.num_chroma_bins = num_chroma_bins
        
        # Create two separate ResNet backbones
        self.mel_backbone = self._create_resnet_backbone(in_channels, use_pretrained)
        self.chroma_backbone = self._create_resnet_backbone(in_channels, use_pretrained)
        
        # Optional: Projection layer to combine features if needed
        self.projection = nn.Sequential(
            nn.Conv2d(self.out_channels * 2, self.out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU(inplace=True)
        )
    
    def _create_resnet_backbone(self, in_channels, use_pretrained):
        resnet = models.resnet18(pretrained=use_pretrained)
        
        # Modify the first conv layer to accept single-channel input
        first_conv = nn.Conv2d(
            in_channels=in_channels,  # 1 channel for spectrograms
            out_channels=64,
            kernel_size=(1, 1),
            stride=1,
            padding=1,
            bias=False
        )
        
        # If using pretrained weights, adapt them for single channel input
        if use_pretrained:
            first_conv.weight.data = torch.sum(
                resnet.conv1.weight.data, dim=1, keepdim=True
            )
        
        # Create a sequential model with all ResNet layers except final FC
        backbone = nn.Sequential(
            first_conv,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        )
        
        return backbone
    
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x: Input tensor of shape (batch_size, 1, num_total_bins, time_steps)
               where num_total_bins = num_mel_bins + num_chroma_bins = 140
        
        Returns:
            Combined feature maps from both backbones
        """
        batch_size, channels, height, width = x.shape
        
        # Split the input into mel and chroma components
        mel_input = x[:, :, :self.num_mel_bins, :]
        chroma_input = x[:, :, self.num_mel_bins:self.num_mel_bins+self.num_chroma_bins, :]
        
        # Process mel features
        mel_features = self.mel_backbone(mel_input)
        
        # Process chroma features
        chroma_features = self.chroma_backbone(chroma_input)
        
        # Combine features from both networks
        # Method 1: Concatenate along channel dimension
        # We need to make sure spatial dimensions match
        
        # Interpolate chroma features to match mel feature spatial dimensions if needed
        if mel_features.shape[2:] != chroma_features.shape[2:]:
            chroma_features = nn.functional.interpolate(
                chroma_features,
                size=mel_features.shape[2:],
                mode='bilinear',
                align_corners=False
            )
        
        # Concatenate features along channel dimension
        combined_features = torch.cat([mel_features, chroma_features], dim=1)
        
        # Optional: Project back to original feature dimension
        combined_features = self.projection(combined_features)
        
        return combined_features


