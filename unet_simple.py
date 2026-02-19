"""
Simple U-Net Implementation for Image Segmentation
===================================================

U-Net is a convolutional neural network architecture designed for image segmentation.
It was originally developed for biomedical image segmentation and has a distinctive
U-shaped architecture with:
1. An encoder (downsampling path) that captures context
2. A decoder (upsampling path) that enables precise localization
3. Skip connections that help preserve spatial information

This implementation is beginner-friendly with detailed comments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Double Convolution Block
    ------------------------
    This is a basic building block used throughout U-Net.
    It applies: Conv -> BatchNorm -> ReLU -> Conv -> BatchNorm -> ReLU
    
    Args:
        in_channels: number of input channels
        out_channels: number of output channels
    """
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            # First convolution: 3x3 kernel, padding=1 keeps the spatial dimensions
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),  # Normalize to stabilize training
            nn.ReLU(inplace=True),          # Non-linear activation
            
            # Second convolution: another 3x3 kernel
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):
    """
    Downsampling Block (Encoder)
    ----------------------------
    This reduces the spatial dimensions while increasing the number of features.
    It applies: MaxPool -> DoubleConv
    
    MaxPooling reduces spatial dimensions by half (e.g., 256x256 -> 128x128)
    """
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),  # 2x2 pooling reduces H and W by factor of 2
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """
    Upsampling Block (Decoder)
    --------------------------
    This increases the spatial dimensions while reducing the number of features.
    It applies: Upsample -> Concatenate with skip connection -> DoubleConv
    
    The skip connection (from encoder) helps preserve fine-grained spatial details.
    """
    def __init__(self, in_channels, out_channels):
        super(Up, self).__init__()
        
        # Upsampling: doubles the spatial dimensions
        # We use bilinear interpolation (smooth and works well)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        # After concatenating with skip connection, we have in_channels features
        # We reduce them to out_channels
        self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1, x2):
        """
        Args:
            x1: input from the previous layer (lower resolution)
            x2: skip connection from encoder (same resolution as output)
        """
        # Upsample x1 to match x2's spatial dimensions
        x1 = self.up(x1)
        
        # Concatenate along the channel dimension
        # If x1 is [B, C1, H, W] and x2 is [B, C2, H, W]
        # Result will be [B, C1+C2, H, W]
        x = torch.cat([x2, x1], dim=1)
        
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net Architecture
    ------------------
    Complete U-Net model for semantic segmentation.
    
    Architecture overview:
    - Encoder: 4 downsampling steps (each halves spatial dimensions)
    - Bottleneck: the lowest point of the U
    - Decoder: 4 upsampling steps (each doubles spatial dimensions)
    - Skip connections: connect corresponding encoder-decoder levels
    
    Args:
        n_channels: number of input channels (e.g., 3 for RGB, 1 for grayscale)
        n_classes: number of output classes (e.g., 2 for binary segmentation)
    """
    def __init__(self, n_channels=3, n_classes=2):
        super(UNet, self).__init__()
        
        # Initial convolution (no downsampling yet)
        # Input: [B, n_channels, H, W] -> Output: [B, 64, H, W]
        self.inc = DoubleConv(n_channels, 64)
        
        # ENCODER (Downsampling path)
        # Each step halves spatial dimensions and typically doubles channels
        self.down1 = Down(64, 128)    # H/2, W/2
        self.down2 = Down(128, 256)   # H/4, W/4
        self.down3 = Down(256, 512)   # H/8, W/8
        self.down4 = Down(512, 1024)  # H/16, W/16
        
        # DECODER (Upsampling path)
        # Each step doubles spatial dimensions
        # Note: input channels are doubled because of skip connections
        self.up1 = Up(1024 + 512, 512)   # Concatenate with down3 output
        self.up2 = Up(512 + 256, 256)    # Concatenate with down2 output
        self.up3 = Up(256 + 128, 128)    # Concatenate with down1 output
        self.up4 = Up(128 + 64, 64)      # Concatenate with inc output
        
        # Final 1x1 convolution to get the desired number of output classes
        # Maps from 64 feature channels to n_classes
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)
    
    def forward(self, x):
        """
        Forward pass through U-Net
        
        Args:
            x: input image [batch_size, n_channels, height, width]
            
        Returns:
            segmentation map [batch_size, n_classes, height, width]
        """
        # ENCODER PATH
        # Save outputs for skip connections
        x1 = self.inc(x)      # [B, 64, H, W]
        x2 = self.down1(x1)   # [B, 128, H/2, W/2]
        x3 = self.down2(x2)   # [B, 256, H/4, W/4]
        x4 = self.down3(x3)   # [B, 512, H/8, W/8]
        x5 = self.down4(x4)   # [B, 1024, H/16, W/16] - bottleneck
        
        # DECODER PATH
        # Use skip connections from encoder
        x = self.up1(x5, x4)  # [B, 512, H/8, W/8]
        x = self.up2(x, x3)   # [B, 256, H/4, W/4]
        x = self.up3(x, x2)   # [B, 128, H/2, W/2]
        x = self.up4(x, x1)   # [B, 64, H, W]
        
        # Final classification layer
        logits = self.outc(x)  # [B, n_classes, H, W]
        
        return logits


def test_unet():
    """
    Simple test function to verify the U-Net works correctly
    """
    print("Testing U-Net Architecture...")
    print("-" * 50)
    
    # Create a model for RGB images with 2 output classes (binary segmentation)
    model = UNet(n_channels=3, n_classes=2)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()
    
    # Test with a sample input
    # Batch size=2, 3 channels (RGB), 256x256 image
    sample_input = torch.randn(2, 3, 256, 256)
    
    print(f"Input shape: {sample_input.shape}")
    
    # Forward pass
    with torch.no_grad():  # Don't need gradients for testing
        output = model(sample_input)
    
    print(f"Output shape: {output.shape}")
    print()
    
    # Verify output shape
    expected_shape = (2, 2, 256, 256)  # [batch, classes, height, width]
    assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"
    
    print("✓ U-Net test passed successfully!")
    print()
    
    # Show architecture summary
    print("Architecture Summary:")
    print("-" * 50)
    print(model)


if __name__ == "__main__":
    # Run the test when script is executed directly
    test_unet()
