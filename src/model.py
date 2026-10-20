import torch
import torch.nn as nn
import torch.nn.functional as F

class ResUNetABlock(nn.Module):
    """
    ResUNet-a Building Block:
    Parallel branches with different dilation rates (d), 
    each consisting of BatchNorm -> ReLU -> Conv2D -> BatchNorm -> ReLU -> Conv2D,
    followed by an element-wise addition and a residual shortcut.
    """
    def __init__(self, in_channels, out_channels, dilations=[1, 3, 15, 31]):
        super().__init__()
        self.branches = nn.ModuleList()

        for d in dilations:
            branch = nn.Sequential(
                nn.BatchNorm2d(in_channels),
                nn.ReLU(),
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=d, dilation=d),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=d, dilation=d)
            )
            self.branches.append(branch)
            
        # Shortcut to match dimensions if channels or shapes differ
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        # Sum outputs of all parallel dilation branches (addition)
        out = sum(branch(x) for branch in self.branches)
        return out + identity


class PSPPooling(nn.Module):
    """
    Pyramid Scene Parsing Pooling Layer:
    Splits input into multi-scale pooling grids (1x1, 2x2, 4x4, 8x8),
    applies max pooling, restores dimensions via upsampling, 
    applies 1x1 convolutions, concatenates, and fuses with a final 1x1 conv.
    """
    def __init__(self, in_channels):
        super().__init__()

        # Reduce channels for each pooled feature map to 1/4 of the input channels
        reduced_channels = in_channels // 4
        # Define 4 pooling scales for multi-scale feature extraction
        self.pool_scales = [1, 2, 4, 8]

        # Create a list of sequential modules for each pooling scale
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveMaxPool2d(output_size=scale),
                nn.Conv2d(in_channels, reduced_channels, kernel_size=1),
                nn.BatchNorm2d(reduced_channels),
                nn.ReLU()
            ) for scale in self.pool_scales
        ])
        
        # Calculate how many channels will be concatenated: original + pooled features (1024 + 256*4 = 2048)
        total_channels = in_channels + reduced_channels * len(self.pool_scales)
        # Final 1x1 convolution to reduce the concatenated channels back to the original input channels
        self.final_conv = nn.Sequential(
            nn.Conv2d(total_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU()
        )

    def forward(self, x):
        h, w = x.shape[2], x.shape[3] # Store original height and width for upsampling later
        out = [x] # Store original features to concatenate later
        
        for stage in self.stages:
            # Apply each pooling scales a adaptive pooling + convolution 1x1
            p = stage(x)
            # Restore the original DIM 
            p_up = F.interpolate(p, size=(h, w), mode='bilinear', align_corners=True)
            # Append the upsampled pooled features to the output list (x, p_up1, p_up2, p_up3, p_up4)
            out.append(p_up)
            
        # Concatenate all features along the channel dimension [B, 1024 + 256*4, H, W]
        concat = torch.cat(out, dim=1)
        # Apply final_conv to reduce the concatenated channels back to the original input channels [B, 1024, H, W]
        return self.final_conv(concat)


class ResUNetA_d6(nn.Module):
    """
    Complete ResUNet-a d6 Architecture:
    Encoder (downward path with Conv2D 1/2 and specific dilations),
    PSP Pooling at the deepest level (1024 channels),
    Decoder (upward path with bilinear upsampling and skip connections),
    Final PSP Pooling and classification layer.
    """
    def __init__(self, in_channels=3, num_classes=3):
        super().__init__()
        
        # Initial Conv2D (1x1) mapping input to 32 channels
        self.init_conv = nn.Conv2d(in_channels, 32, kernel_size=1)
        
        # Encoder 
        self.enc1 = ResUNetABlock(32, 32, dilations=[1, 3, 15, 31])
        self.down1 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1) # Conv2D 1/2
        
        self.enc2 = ResUNetABlock(64, 64, dilations=[1, 3, 15, 31])
        self.down2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1) # Conv2D 1/2
        
        self.enc3 = ResUNetABlock(128, 128, dilations=[1, 3, 15])
        self.down3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1) # Conv2D 1/2
        
        self.enc4 = ResUNetABlock(256, 256, dilations=[1, 3, 15])
        self.down4 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1) # Conv2D 1/2
        
        self.enc5 = ResUNetABlock(512, 512, dilations=[1])
        self.down5 = nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1) # Conv2D 1/2
        
        # Deepest level and First PSP Pooling
        self.deepest_block = ResUNetABlock(1024, 1024, dilations=[1])
        self.psp = PSPPooling(1024) # PSP Pooling (fundo)
        
        # Decoder with skip connections (upsampling + concatenation with encoder features)
        self.up5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec5 = ResUNetABlock(1024 + 512, 512, dilations=[1])
        
        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec4 = ResUNetABlock(512 + 256, 256, dilations=[1, 3, 15])
        
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec3 = ResUNetABlock(256 + 128, 128, dilations=[1, 3, 15])
        
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec2 = ResUNetABlock(128 + 64, 64, dilations=[1, 3, 15, 31])
        
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec1 = ResUNetABlock(64 + 32, 32, dilations=[1, 3, 15, 31])

        #Second PSP Pooling 
        self.psp_final = PSPPooling(64)

        # Final classification layer after combining with initial features (e0)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)
        
                
    def forward(self, x):
        # Initial feature mapping
        e0 = self.init_conv(x)
        
        # Encoder Down-path
        e1 = self.enc1(e0)
        d1 = self.down1(e1)
        
        e2 = self.enc2(d1)
        d2 = self.down2(e2)
        
        e3 = self.enc3(d2)
        d3 = self.down3(e3)
        
        e4 = self.enc4(d3)
        d4 = self.down4(e4)
        
        e5 = self.enc5(d4)
        d5 = self.down5(e5)
        
        # Deepest level processing and PSP Pooling
        b = self.deepest_block(d5)
        b = self.psp(b) 
        
        # Decoder up-path with skip connections (Combine)
        u5 = self.up5(b)
        u5 = torch.cat([u5, e5], dim=1)
        dec5 = self.dec5(u5)
        
        u4 = self.up4(dec5)
        u4 = torch.cat([u4, e4], dim=1)
        dec4 = self.dec4(u4)
        
        u3 = self.up3(dec4)
        u3 = torch.cat([u3, e3], dim=1)
        dec3 = self.dec3(u3)
        
        u2 = self.up2(dec3)
        u2 = torch.cat([u2, e2], dim=1)
        dec2 = self.dec2(u2)
        
        u1 = self.up1(dec2)
        u1 = torch.cat([u1, e1], dim=1)
        dec1 = self.dec1(u1)

        # Final combination with initial features (e0)
        dec_final_combine = torch.cat([dec1, e0], dim=1) 
        
        # Final PSP Pooling before classification
        dec_psp = self.psp_final(dec_final_combine)
        
        # Final classification layer
        return self.final_conv(dec_psp)