import torch
import torch.nn as nn
import torch.nn.functional as F
from .conv import Conv, autopad

class NoiseAdaptiveChannelAttention(nn.Module):
    """Noise adaptive channel attention for SAR images."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)

class SAAC(nn.Module):
    """SAR Anti-Speckle Adaptive Convolutional Block."""
    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.gn = nn.GroupNorm(num_groups=min(c2, 32), num_channels=c2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
        
        # Gated Residual
        self.gate = nn.Sequential(
            nn.Conv2d(c2, c2, 1, bias=False),
            nn.Sigmoid()
        )
        
        # Noise Adaptive Channel Attention
        self.attention = NoiseAdaptiveChannelAttention(c2)

    def forward(self, x):
        x = self.act(self.gn(self.conv(x)))
        # Gated Residual
        gate_val = self.gate(x)
        x = x + gate_val * x
        # Attention
        x = self.attention(x)
        return x

class TFPN_Fusion(nn.Module):
    """Temporal Fusion Unit for 2 frames. Supports both explicit pair and buffered mode."""
    def __init__(self, c1, c2):
        super().__init__()
        self.conv = Conv(c1 * 2, c2, 1) # 1x1 conv to fuse concatenated features
        self.register_buffer('prev_feat', None, persistent=False)

    def forward(self, x):
        # Case 1: x is a list/tuple of [feat_t, feat_t_minus_1] (Explicit Pair Mode)
        if isinstance(x, (list, tuple)) and len(x) == 2:
            return self.conv(torch.cat(x, 1))
        
        # Case 2: x is a single tensor (Buffered Mode for inference or single-stream training)
        # If we are training and it's a single tensor, we simulate temporal by repeating
        if self.training:
            return self.conv(torch.cat([x, x], 1))
            
        # Inference: use buffer
        if self.prev_feat is None or self.prev_feat.shape != x.shape:
            self.prev_feat = x.detach()
            return self.conv(torch.cat([x, x], 1))
        
        out = self.conv(torch.cat([x, self.prev_feat], 1))
        self.prev_feat = x.detach()
        return out

class CSAF(nn.Module):
    """Cross-Scale Attention Fusion."""
    def __init__(self, c1, c2):
        super().__init__()
        # c1 is a list of channels from different scales
        self.conv1 = Conv(sum(c1), c2, 1)
        self.attention = NoiseAdaptiveChannelAttention(c2)

    def forward(self, x):
        # x is a list of features from different scales
        # We assume they are already upsampled to the same spatial size if needed
        # Or we can handle resizing here
        target_size = x[0].shape[2:]
        resized_x = [F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False) if feat.shape[2:] != target_size else feat for feat in x]
        out = torch.cat(resized_x, 1)
        return self.attention(self.conv1(out))

from .head import Detect

class Detect_ReID(Detect):
    """Detection head with ReID embedding branch."""
    def __init__(self, nc=80, embed_dim=128, ch=()):
        super().__init__(nc, ch)
        
        # ReID head
        c4 = [max(x // 4, embed_dim) for x in ch]
        self.cv4 = nn.ModuleList(nn.Sequential(
            Conv(x, c4[i], 3), 
            Conv(c4[i], c4[i], 3), 
            nn.Conv2d(c4[i], embed_dim, 1)
        ) for i, x in enumerate(ch))
        self.embed_dim = embed_dim

    def forward(self, x):
        """Standard detection head with optional ReID embedding extraction."""
        # 1. ReID branch (Feature maps for each scale)
        # We MUST do this before super().forward(x) because super().forward(x) 
        # modifies the input list 'x' in-place in YOLOv11/v8.
        if not self.training:
            self.last_embeds = [self.cv4[i](x[i]) for i in range(self.nl)]
            
        # 2. Standard detection (Box + Score)
        res = super().forward(x)
        
        return res
