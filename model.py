import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small

class FocalLoss(nn.Module):
    """
    Focal Loss for semantic segmentation.

    Adapted from https://arxiv.org/abs/1708.02002
    """

    def __init__(self, alpha=0.25, gamma=2.0, ignore_index=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', ignore_index=self.ignore_index)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels // 2, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class UNetMobileNetV3(nn.Module):
    """
    U-Net with MobileNetV3 backbone for semantic segmentation.

    Encoder: MobileNetV3 features
    Decoder: Standard U-Net decoder
    """

    def __init__(self, n_channels=3, n_classes=21, bilinear=False, backbone='mobilenet_v3_small'):
        super(UNetMobileNetV3, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        # Load MobileNetV3 backbone
        if backbone == 'mobilenet_v3_small':
            mobilenet = mobilenet_v3_small(pretrained=True)
        else:
            raise ValueError("Unsupported backbone")

        # Encoder features
        self.inc = DoubleConv(n_channels, 64)
        self.encoder1 = mobilenet.features[0:2]  # First conv + bn + relu
        self.encoder2 = mobilenet.features[2:4]  # InvertedResidual blocks
        self.encoder3 = mobilenet.features[4:7]
        self.encoder4 = mobilenet.features[7:11]
        self.encoder5 = mobilenet.features[11:]  # Last layers

        # Decoder
        self.up1 = Up(576, 256, bilinear)  # Adjust channels based on MobileNetV3
        self.up2 = Up(256, 128, bilinear)
        self.up3 = Up(128, 64, bilinear)
        self.up4 = Up(64, 64, bilinear)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

        # Freeze backbone if needed
        self.freeze_backbone = False

    def freeze_encoder(self):
        """Freeze the encoder layers."""
        for param in self.encoder1.parameters():
            param.requires_grad = False
        for param in self.encoder2.parameters():
            param.requires_grad = False
        for param in self.encoder3.parameters():
            param.requires_grad = False
        for param in self.encoder4.parameters():
            param.requires_grad = False
        for param in self.encoder5.parameters():
            param.requires_grad = False
        self.freeze_backbone = True

    def unfreeze_encoder(self):
        """Unfreeze the encoder layers."""
        for param in self.encoder1.parameters():
            param.requires_grad = True
        for param in self.encoder2.parameters():
            param.requires_grad = True
        for param in self.encoder3.parameters():
            param.requires_grad = True
        for param in self.encoder4.parameters():
            param.requires_grad = True
        for param in self.encoder5.parameters():
            param.requires_grad = True
        self.freeze_backbone = False

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.encoder1(x)
        x3 = self.encoder2(x2)
        x4 = self.encoder3(x3)
        x5 = self.encoder4(x4)
        x6 = self.encoder5(x5)

        # Decoder
        x = self.up1(x6, x5)
        x = self.up2(x, x4)
        x = self.up3(x, x3)
        x = self.up4(x, x2)
        logits = self.outc(x)
        return logits

def get_model(config):
    """
    Get the model instance.

    Args:
        config: Configuration object.

    Returns:
        nn.Module: The model.
    """
    model = UNetMobileNetV3(n_channels=3, n_classes=config.NUM_CLASSES, backbone=config.BACKBONE)
    if config.FREEZE_BACKBONE:
        model.freeze_encoder()
    return model

def get_criterion(config):
    """
    Get the loss function.

    Args:
        config: Configuration object.

    Returns:
        nn.Module: The loss function.
    """
    return FocalLoss(alpha=config.FOCAL_ALPHA, gamma=config.FOCAL_GAMMA)