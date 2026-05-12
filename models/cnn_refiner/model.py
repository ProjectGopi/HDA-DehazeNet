import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


class PixelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mask = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.mask(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels, use_attention=False):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.attention = nn.Sequential(
            ChannelAttention(channels),
            PixelAttention(channels)
        ) if use_attention else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.attention(self.block(x)))


class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, n_residual=2, use_attention=False):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.res_blocks = nn.Sequential(*[
            ResidualBlock(out_ch, use_attention=use_attention)
            for _ in range(n_residual)
        ])
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        feat = self.res_blocks(self.conv(x))
        return feat, self.pool(feat)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, n_residual=2, use_attention=False):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        self.res_blocks = nn.Sequential(*[
            ResidualBlock(out_ch, use_attention=use_attention)
            for _ in range(n_residual)
        ])

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.res_blocks(self.conv(x))


class TransmissionRefiner(nn.Module):
    """
    U-Net style network that predicts a residual correction over a
    DCP-initialized transmission map.

    Input: RGB hazy image concatenated with classical transmission.
    Output modes:
        residual: tensor residual; final t = t_classical + residual
        physics_dual: residual plus a spatial atmospheric-light map
    """

    def __init__(
        self,
        n_residual_encoder=2,
        n_residual_bottleneck=4,
        n_residual_decoder=2,
        output_mode='residual',
        use_attention=False
    ):
        super().__init__()
        if output_mode not in ('residual', 'physics_dual'):
            raise ValueError(f'Unknown output_mode: {output_mode}')

        self.output_mode = output_mode
        self.enc1 = EncoderBlock(4,   32,  n_residual=n_residual_encoder, use_attention=use_attention)
        self.enc2 = EncoderBlock(32,  64,  n_residual=n_residual_encoder, use_attention=use_attention)
        self.enc3 = EncoderBlock(64,  128, n_residual=n_residual_encoder, use_attention=use_attention)
        self.enc4 = EncoderBlock(128, 256, n_residual=n_residual_encoder, use_attention=use_attention)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            *[
                ResidualBlock(512, use_attention=use_attention)
                for _ in range(n_residual_bottleneck)
            ]
        )

        self.dec4 = DecoderBlock(512, 256, 256, n_residual=n_residual_decoder, use_attention=use_attention)
        self.dec3 = DecoderBlock(256, 128, 128, n_residual=n_residual_decoder, use_attention=use_attention)
        self.dec2 = DecoderBlock(128, 64,  64,  n_residual=n_residual_decoder, use_attention=use_attention)
        self.dec1 = DecoderBlock(64,  32,  32,  n_residual=n_residual_decoder, use_attention=use_attention)

        if output_mode == 'residual':
            self.head = nn.Conv2d(32, 1, 1)
        else:
            self.transmission_head = nn.Conv2d(32, 1, 1)
            self.atmosphere_head = nn.Sequential(
                nn.Conv2d(32, 16, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 3, 1)
            )

    def forward(self, x):
        s1, x = self.enc1(x)
        s2, x = self.enc2(x)
        s3, x = self.enc3(x)
        s4, x = self.enc4(x)
        x = self.bottleneck(x)
        x = self.dec4(x, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)

        if self.output_mode == 'residual':
            return self.head(x)

        return {
            'transmission_residual': torch.tanh(self.transmission_head(x)),
            'atmosphere': torch.sigmoid(self.atmosphere_head(x))
        }
