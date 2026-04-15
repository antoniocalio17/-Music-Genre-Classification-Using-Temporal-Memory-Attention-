from src.components.backbone_v1 import ClassificationBackbone
from src.components.backbone_v2 import DualResNetAudioBackbone
from src.components.backbone_v3 import OptimizedMelBackbone
from src.components.backbone_v4 import ResNet18AudioBackbone
from src.components.encoder_v1 import EncodingLayer
from src.components.attention_v1 import TemporalMemoryAttention
from src.components.head_v1 import ClassificationHead

import torch
import torch.nn as nn
import torch.nn.functional as F

class ClassificationTMANet(nn.Module):
    def __init__(self, key_channels, value_channels, num_classes, chroma=True):
        super().__init__()
        self.backbone = ClassificationBackbone(chroma=chroma)
        self.in_channels = self.backbone.out_channels

        # Encoding layers
        self.key_encoder = EncodingLayer(self.in_channels, key_channels)
        self.value_encoder = EncodingLayer(self.in_channels, value_channels)

        # Temporal Memory Attention
        self.tma = TemporalMemoryAttention()

        # Classification head
        self.classifier = ClassificationHead(2 * value_channels, num_classes)

    def forward(self, memory_spectrograms, query_spectrogram):
        """
        Args:
            memory_spectrograms: Tensor of shape (B, T, C, H, W)
            query_spectrogram: Tensor of shape (B, C, H, W)
        Returns:
            class_probs: Probability distribution over K classes (shape: [B, K])
        """
        # Get tensor's dimensions
        B, T, C, H, W = memory_spectrograms.shape # B= batch size, T= number of time frames, C= number of channels, H= height, W= width
        
        # Process memory spectrograms through backbone
        memory_combined = memory_spectrograms.reshape(B * T, C, H, W)
        memory_feats = self.backbone(memory_combined)
        
        # Process query spectrograms through backbone, extract features from the query
        query_feats = self.backbone(query_spectrogram)
        
        # Get spatial dimensions after backbone
        _, C_out, H_out, W_out = memory_feats.shape
        
        # Reshape memory features
        memory_feats = memory_feats.view(B, T, C_out, H_out, W_out)
        
        # Encode keys and values
        memory_feats_flat = memory_feats.reshape(-1, C_out, H_out, W_out)
        mk = self.key_encoder(memory_feats_flat)
        mv = self.value_encoder(memory_feats_flat)
        
        # Reshape back with temporal dimension
        mk = mk.view(B, T, -1, H_out, W_out)
        mv = mv.view(B, T, -1, H_out, W_out)
        
        # Encode query
        qk = self.key_encoder(query_feats)  # (B, CK, H', W')
        qv = self.value_encoder(query_feats)  # (B, CV, H', W')

        # Apply Temporal Memory Attention for each batch item
        contexts = []
        for b in range(B):
            context = self.tma(mk[b], mv[b], qk[b])
            contexts.append(context)
        context = torch.stack(contexts, dim=0)

        # Feature aggregation (concatenation)
        aggregated = torch.cat([context, qv], dim=1)  # (B, 2*CV, H', W')

        # Classification
        logits = self.classifier(aggregated)
        return logits

    def get_embeddings(self, memory_spectrograms, query_spectrogram):
        """
        Extract feature embeddings from the model before classification.
        
        Args:
            memory_spectrograms: Tensor of shape (B, T, C, H, W)
            query_spectrogram: Tensor of shape (B, C, H, W)
        
        Returns:
            embeddings: Feature embeddings before classification (shape: [B, 2*value_channels])
        """
        # Get dimensions
        B, T, C, H, W = memory_spectrograms.shape
        
        # Process memory spectrograms through backbone
        memory_combined = memory_spectrograms.reshape(B * T, C, H, W)
        memory_feats = self.backbone(memory_combined)
        
        # Process query spectrograms through backbone
        query_feats = self.backbone(query_spectrogram)
        
        # Get spatial dimensions after backbone
        _, C_out, H_out, W_out = memory_feats.shape
        
        # Reshape memory features
        memory_feats = memory_feats.view(B, T, C_out, H_out, W_out)
        
        # Encode keys and values
        memory_feats_flat = memory_feats.reshape(-1, C_out, H_out, W_out)
        mk = self.key_encoder(memory_feats_flat)
        mv = self.value_encoder(memory_feats_flat)
        
        # Reshape back with temporal dimension
        mk = mk.view(B, T, -1, H_out, W_out)
        mv = mv.view(B, T, -1, H_out, W_out)
        
        # Encode query
        qk = self.key_encoder(query_feats)  # (B, CK, H', W')
        qv = self.value_encoder(query_feats)  # (B, CV, H', W')

        # Apply Temporal Memory Attention for each batch item
        contexts = []
        for b in range(B):
            context = self.tma(mk[b], mv[b], qk[b])
            contexts.append(context)
        context = torch.stack(contexts, dim=0)

        # Feature aggregation (concatenation)
        aggregated = torch.cat([context, qv], dim=1)  # (B, 2*CV, H', W')
        
        # Global average pooling to get embeddings
        embeddings = F.adaptive_avg_pool2d(aggregated, 1).squeeze(-1).squeeze(-1)
        
        return embeddings

class OptClassificationTMANet(nn.Module):
    def __init__(self, key_channels, value_channels, num_classes, chroma=True):
        super().__init__()
        self.backbone = OptimizedMelBackbone()
        self.in_channels = self.backbone.out_channels

        # Encoding layers
        self.key_encoder = EncodingLayer(self.in_channels, key_channels)
        self.value_encoder = EncodingLayer(self.in_channels, value_channels)

        # Temporal Memory Attention
        self.tma = TemporalMemoryAttention()

        # Classification head
        self.classifier = ClassificationHead(2 * value_channels, num_classes)

    def forward(self, memory_spectrograms, query_spectrogram):
        """
        Args:
            memory_spectrograms: Tensor of shape (B, T, C, H, W)
            query_spectrogram: Tensor of shape (B, C, H, W)
        Returns:
            class_probs: Probability distribution over K classes (shape: [B, K])
        """
        # Get dimensions
        B, T, C, H, W = memory_spectrograms.shape
        
        # Process memory spectrograms through backbone
        memory_combined = memory_spectrograms.reshape(B * T, C, H, W)
        memory_feats = self.backbone(memory_combined)
        
        # Process query spectrograms through backbone
        query_feats = self.backbone(query_spectrogram)
        
        # Get spatial dimensions after backbone
        _, C_out, H_out, W_out = memory_feats.shape
        
        # Reshape memory features
        memory_feats = memory_feats.view(B, T, C_out, H_out, W_out)
        
        # Encode keys and values
        memory_feats_flat = memory_feats.reshape(-1, C_out, H_out, W_out)
        mk = self.key_encoder(memory_feats_flat)
        mv = self.value_encoder(memory_feats_flat)
        
        # Reshape back with temporal dimension
        mk = mk.view(B, T, -1, H_out, W_out)
        mv = mv.view(B, T, -1, H_out, W_out)
        
        # Encode query
        qk = self.key_encoder(query_feats)  # (B, CK, H', W')
        qv = self.value_encoder(query_feats)  # (B, CV, H', W')

        # Apply Temporal Memory Attention for each batch item
        contexts = []
        for b in range(B):
            context = self.tma(mk[b], mv[b], qk[b])
            contexts.append(context)
        context = torch.stack(contexts, dim=0)

        # Feature aggregation (concatenation)
        aggregated = torch.cat([context, qv], dim=1)  # (B, 2*CV, H', W')

        # Classification
        logits = self.classifier(aggregated)
        return logits

    def get_embeddings(self, memory_spectrograms, query_spectrogram):
        """
        Extract feature embeddings from the model before classification.
        
        Args:
            memory_spectrograms: Tensor of shape (B, T, C, H, W)
            query_spectrogram: Tensor of shape (B, C, H, W)
        
        Returns:
            embeddings: Feature embeddings before classification (shape: [B, 2*value_channels])
        """
        # Get dimensions
        B, T, C, H, W = memory_spectrograms.shape
        
        # Process memory spectrograms through backbone
        memory_combined = memory_spectrograms.reshape(B * T, C, H, W)
        memory_feats = self.backbone(memory_combined)
        
        # Process query spectrograms through backbone
        query_feats = self.backbone(query_spectrogram)
        
        # Get spatial dimensions after backbone
        _, C_out, H_out, W_out = memory_feats.shape
        
        # Reshape memory features
        memory_feats = memory_feats.view(B, T, C_out, H_out, W_out)
        
        # Encode keys and values
        memory_feats_flat = memory_feats.reshape(-1, C_out, H_out, W_out)
        mk = self.key_encoder(memory_feats_flat)
        mv = self.value_encoder(memory_feats_flat)
        
        # Reshape back with temporal dimension
        mk = mk.view(B, T, -1, H_out, W_out)
        mv = mv.view(B, T, -1, H_out, W_out)
        
        # Encode query
        qk = self.key_encoder(query_feats)  # (B, CK, H', W')
        qv = self.value_encoder(query_feats)  # (B, CV, H', W')

        # Apply Temporal Memory Attention for each batch item
        contexts = []
        for b in range(B):
            context = self.tma(mk[b], mv[b], qk[b])
            contexts.append(context)
        context = torch.stack(contexts, dim=0)

        # Feature aggregation (concatenation)
        aggregated = torch.cat([context, qv], dim=1)  # (B, 2*CV, H', W')
        
        # Global average pooling to get embeddings
        embeddings = F.adaptive_avg_pool2d(aggregated, 1).squeeze(-1).squeeze(-1)
        
        return embeddings

class ResNetClassificationTMANet(nn.Module):
    def __init__(self, key_channels, value_channels, num_classes, chroma=True):
        super().__init__()
        self.backbone = ResNet18AudioBackbone()
        self.in_channels = 512

        self.key_encoder = EncodingLayer(self.in_channels, key_channels)
        self.value_encoder = EncodingLayer(self.in_channels, value_channels)

        self.tma = TemporalMemoryAttention()
        self.classifier = ClassificationHead(2 * value_channels, num_classes)

    def forward(self, memory_spectrograms, query_spectrogram):
        """
        Args:
            memory_spectrograms: Tensor of shape (B, T, C, H, W)
            query_spectrogram: Tensor of shape (B, C, H, W)
        Returns:
            class_probs: Probability distribution over K classes (shape: [B, K])
        """
        # Get dimensions
        B, T, C, H, W = memory_spectrograms.shape
        
        # Process memory spectrograms through backbone
        memory_combined = memory_spectrograms.reshape(B * T, C, H, W)
        memory_feats = self.backbone(memory_combined)
        
        # Process query spectrograms through backbone
        query_feats = self.backbone(query_spectrogram)
        
        # Get spatial dimensions after backbone
        _, C_out, H_out, W_out = memory_feats.shape
        
        # Reshape memory features
        memory_feats = memory_feats.view(B, T, C_out, H_out, W_out)
        
        # Encode keys and values
        memory_feats_flat = memory_feats.reshape(-1, C_out, H_out, W_out)
        mk = self.key_encoder(memory_feats_flat)
        mv = self.value_encoder(memory_feats_flat)
        
        # Reshape back with temporal dimension
        mk = mk.view(B, T, -1, H_out, W_out)
        mv = mv.view(B, T, -1, H_out, W_out)
        
        # Encode query
        qk = self.key_encoder(query_feats)  # (B, CK, H', W')
        qv = self.value_encoder(query_feats)  # (B, CV, H', W')

        # Apply Temporal Memory Attention for each batch item
        contexts = []
        for b in range(B):
            context = self.tma(mk[b], mv[b], qk[b])
            contexts.append(context)
        context = torch.stack(contexts, dim=0)

        # Feature aggregation (concatenation)
        aggregated = torch.cat([context, qv], dim=1)  # (B, 2*CV, H', W')

        # Classification
        logits = self.classifier(aggregated)
        return logits

    def get_embeddings(self, memory_spectrograms, query_spectrogram):
        """
        Extract feature embeddings from the model before classification.
        
        Args:
            memory_spectrograms: Tensor of shape (B, T, C, H, W)
            query_spectrogram: Tensor of shape (B, C, H, W)
        
        Returns:
            embeddings: Feature embeddings before classification (shape: [B, 2*value_channels])
        """
        # Get dimensions
        B, T, C, H, W = memory_spectrograms.shape
        
        # Process memory spectrograms through backbone
        memory_combined = memory_spectrograms.reshape(B * T, C, H, W)
        memory_feats = self.backbone(memory_combined)
        
        # Process query spectrograms through backbone
        query_feats = self.backbone(query_spectrogram)
        
        # Get spatial dimensions after backbone
        _, C_out, H_out, W_out = memory_feats.shape
        
        # Reshape memory features
        memory_feats = memory_feats.view(B, T, C_out, H_out, W_out)
        
        # Encode keys and values
        memory_feats_flat = memory_feats.reshape(-1, C_out, H_out, W_out)
        mk = self.key_encoder(memory_feats_flat)
        mv = self.value_encoder(memory_feats_flat)
        
        # Reshape back with temporal dimension
        mk = mk.view(B, T, -1, H_out, W_out)
        mv = mv.view(B, T, -1, H_out, W_out)
        
        # Encode query
        qk = self.key_encoder(query_feats)  # (B, CK, H', W')
        qv = self.value_encoder(query_feats)  # (B, CV, H', W')

        # Apply Temporal Memory Attention for each batch item
        contexts = []
        for b in range(B):
            context = self.tma(mk[b], mv[b], qk[b])
            contexts.append(context)
        context = torch.stack(contexts, dim=0)

        # Feature aggregation (concatenation)
        aggregated = torch.cat([context, qv], dim=1)  # (B, 2*CV, H', W')
        
        # Global average pooling to get embeddings
        embeddings = F.adaptive_avg_pool2d(aggregated, 1).squeeze(-1).squeeze(-1)
        
        return embeddings

class DualBBClassificationTMANet(nn.Module):
    def __init__(self, key_channels, value_channels, num_classes):
        super().__init__()
        self.backbone = DualResNetAudioBackbone()
        self.in_channels = self.backbone.out_channels

        # Encoding layers
        self.key_encoder = EncodingLayer(self.in_channels, key_channels)
        self.value_encoder = EncodingLayer(self.in_channels, value_channels)

        # Temporal Memory Attention
        self.tma = TemporalMemoryAttention()

        # Classification head
        self.classifier = ClassificationHead(2 * value_channels, num_classes)

    def forward(self, memory_spectrograms, query_spectrogram):
        """
        Args:
            memory_spectrograms: Tensor of shape (B, T, C, H, W)
            query_spectrogram: Tensor of shape (B, C, H, W)
        Returns:
            class_probs: Probability distribution over K classes (shape: [B, K])
        """
        # Get dimensions
        B, T, C, H, W = memory_spectrograms.shape
        
        # Process memory spectrograms through backbone
        memory_combined = memory_spectrograms.reshape(B * T, C, H, W)
        memory_feats = self.backbone(memory_combined)
        
        # Process query spectrograms through backbone
        query_feats = self.backbone(query_spectrogram)
        
        # Get spatial dimensions after backbone
        _, C_out, H_out, W_out = memory_feats.shape
        
        # Reshape memory features
        memory_feats = memory_feats.view(B, T, C_out, H_out, W_out)
        
        # Encode keys and values
        memory_feats_flat = memory_feats.reshape(-1, C_out, H_out, W_out)
        mk = self.key_encoder(memory_feats_flat)
        mv = self.value_encoder(memory_feats_flat)
        
        # Reshape back with temporal dimension
        mk = mk.view(B, T, -1, H_out, W_out)
        mv = mv.view(B, T, -1, H_out, W_out)
        
        # Encode query
        qk = self.key_encoder(query_feats)  # (B, CK, H', W')
        qv = self.value_encoder(query_feats)  # (B, CV, H', W')

        # Apply Temporal Memory Attention for each batch item
        contexts = []
        for b in range(B):
            context = self.tma(mk[b], mv[b], qk[b])
            contexts.append(context)
        context = torch.stack(contexts, dim=0)

        # Feature aggregation (concatenation)
        aggregated = torch.cat([context, qv], dim=1)  # (B, 2*CV, H', W')

        # Classification
        logits = self.classifier(aggregated)
        return logits

    def get_embeddings(self, memory_spectrograms, query_spectrogram):
        """
        Extract feature embeddings from the model before classification.
        
        Args:
            memory_spectrograms: Tensor of shape (B, T, C, H, W)
            query_spectrogram: Tensor of shape (B, C, H, W)
        
        Returns:
            embeddings: Feature embeddings before classification (shape: [B, 2*value_channels])
        """
        # Get dimensions
        B, T, C, H, W = memory_spectrograms.shape
        
        # Process memory spectrograms through backbone
        memory_combined = memory_spectrograms.reshape(B * T, C, H, W)
        memory_feats = self.backbone(memory_combined)
        
        # Process query spectrograms through backbone
        query_feats = self.backbone(query_spectrogram)
        
        # Get spatial dimensions after backbone
        _, C_out, H_out, W_out = memory_feats.shape
        
        # Reshape memory features
        memory_feats = memory_feats.view(B, T, C_out, H_out, W_out)
        
        # Encode keys and values
        memory_feats_flat = memory_feats.reshape(-1, C_out, H_out, W_out)
        mk = self.key_encoder(memory_feats_flat)
        mv = self.value_encoder(memory_feats_flat)
        
        # Reshape back with temporal dimension
        mk = mk.view(B, T, -1, H_out, W_out)
        mv = mv.view(B, T, -1, H_out, W_out)
        
        # Encode query
        qk = self.key_encoder(query_feats)  # (B, CK, H', W')
        qv = self.value_encoder(query_feats)  # (B, CV, H', W')

        # Apply Temporal Memory Attention for each batch item
        contexts = []
        for b in range(B):
            context = self.tma(mk[b], mv[b], qk[b])
            contexts.append(context)
        context = torch.stack(contexts, dim=0)

        # Feature aggregation (concatenation)
        aggregated = torch.cat([context, qv], dim=1)  # (B, 2*CV, H', W')
        
        # Global average pooling to get embeddings
        embeddings = F.adaptive_avg_pool2d(aggregated, 1).squeeze(-1).squeeze(-1)
        
        return embeddings