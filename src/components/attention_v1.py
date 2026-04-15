import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalMemoryAttention(nn.Module):
    """Temporal Memory Attention module for spectrogram sequences."""
    def forward(self, mk, mv, qk):
        # mk: (T, CK, Freq, Time) - memory keys
        # mv: (T, CV, Freq, Time) - memory values
        # qk: (CK, Freq, Time) - query key
        
        T, CK, H, W = mk.shape
        M = T * H * W
        N = H * W

        # Reshape memory keys and values
        mk_reshaped = mk.view(T, CK, -1).permute(1, 0, 2).reshape(CK, -1)  # (CK, M)
        mv_reshaped = mv.view(T, mv.size(1), -1).permute(0, 2, 1).reshape(-1, mv.size(1))  # (M, CV)

        # Reshape query key
        qk_reshaped = qk.view(CK, -1).permute(1, 0)  # (N, CK)

        # Compute attention scores
        attn_scores = torch.matmul(qk_reshaped, mk_reshaped)  # (N, M)
        attn_weights = F.softmax(attn_scores, dim=1)  # (N, M)

        # Apply attention to memory values
        context = torch.matmul(attn_weights, mv_reshaped)  # (N, CV)

        # Reshape context to match query value dimensions
        context = context.permute(1, 0).view(-1, H, W)  # (CV, H, W)
        return context
