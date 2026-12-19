"""
PyTorch port of the TouchPose multi-task network.

Original (TensorFlow/Keras):
    Ahuja et al., "TouchPose: Hand Pose Prediction, Depth Estimation, and Touch
    Classification from Capacitive Images", UIST 2021.
    https://github.com/eth-siplab/TouchPose/blob/main/src/define_model.py
    (create_MultiTaskTouchPoseNet)

What is kept 1:1 from the original:
    - U-Net: 3 down blocks (2x Conv3x3+ReLU, MaxPool 2x2), bottleneck (2x Conv3x3+ReLU),
      3 up blocks (nearest Upsample x2, symmetric pad of the height to match the skip,
      concat skip, 2x Conv3x3+ReLU), filters (32, 64, 128, 256), no BatchNorm in conv blocks.
    - Pose head reads the FIRST bottleneck conv (bn1, not bn2):
      Flatten -> Dense 256 -> ReLU -> BatchNorm -> Dropout 0.5 -> Dense 128 + ReLU
      -> Dense 63 (joints) and Dense 1 + Sigmoid (touch classification / "visibility").
    - Depth head: 1x1 Conv on the last up block (same resolution as the input).

What differs, because our data differs:
    - Input is 2 channels (side A / side B) at 14x8 instead of 1 channel at 41x72.
      With 14x8 the encoder goes 14x8 -> 7x4 -> 3x2 -> 1x1, so the bottleneck is 1x1x256
      (the original is 5x9x256).
    - Our depth maps are 48x72 and are not on the touch-panel grid, so when depth_size
      differs from the input size the depth output is bilinearly resized to depth_size.
      In the original, depth was registered to the panel pixels; here the skip
      connections cannot rely on that alignment.
    - Keras' Conv2D uses glorot_uniform init; PyTorch's default init is used here.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_relu(in_ch, out_ch):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), nn.ReLU(inplace=True))


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(_conv_relu(in_ch, out_ch), _conv_relu(out_ch, out_ch))
        self.pool = nn.MaxPool2d(2, 2)  # floor, same as Keras MaxPool2D 'valid'

    def forward(self, x):
        c = self.conv(x)
        return c, self.pool(c)


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(_conv_relu(in_ch + skip_ch, out_ch), _conv_relu(out_ch, out_ch))

    def forward(self, x, skip):
        us = F.interpolate(x, scale_factor=2, mode="nearest")
        # Original pads only the height (axis 1 in NHWC) with SYMMETRIC mode at the bottom.
        dh = skip.shape[2] - us.shape[2]
        if dh > 0:
            # 'symmetric' (edge row repeated) == flip of the last dh rows, appended
            us = torch.cat([us, us[:, :, -dh:, :].flip(2)], dim=2)
        return self.conv(torch.cat([us, skip], dim=1))


class TouchPoseNet(nn.Module):
    def __init__(self, in_channels=2, input_size=(14, 8), depth_size=None,
                 filters=(32, 64, 128, 256), n_joints=21):
        super().__init__()
        f = filters
        self.input_size = tuple(input_size)
        self.depth_size = tuple(depth_size) if depth_size is not None else self.input_size

        self.down1 = DownBlock(in_channels, f[0])
        self.down2 = DownBlock(f[0], f[1])
        self.down3 = DownBlock(f[1], f[2])
        self.bottleneck1 = _conv_relu(f[2], f[3])
        self.bottleneck2 = _conv_relu(f[3], f[3])
        self.up1 = UpBlock(f[3], f[2], f[2])
        self.up2 = UpBlock(f[2], f[1], f[1])
        self.up3 = UpBlock(f[1], f[0], f[0])
        self.depth_out = nn.Conv2d(f[0], 1, kernel_size=1)

        # Bottleneck spatial size (floor division by 2, three times)
        h, w = self.input_size
        for _ in range(3):
            h, w = h // 2, w // 2
        if h < 1 or w < 1:
            raise ValueError(f"input_size {input_size} is too small for 3 pooling steps")
        flat = f[3] * h * w

        self.pose_mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),  # Keras order: Dense -> ReLU -> BN -> Dropout
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
        )
        self.pose_out = nn.Linear(128, n_joints * 3)
        self.touch_out = nn.Linear(128, 1)

    def forward(self, x):
        c1, p1 = self.down1(x)
        c2, p2 = self.down2(p1)
        c3, p3 = self.down3(p2)
        bn1 = self.bottleneck1(p3)
        bn2 = self.bottleneck2(bn1)
        u = self.up1(bn2, c3)
        u = self.up2(u, c2)
        u = self.up3(u, c1)

        depth = self.depth_out(u)  # linear activation, as in the original
        if depth.shape[-2:] != self.depth_size:
            depth = F.interpolate(depth, size=self.depth_size, mode="bilinear", align_corners=False)

        fc = self.pose_mlp(bn1)  # the original flattens bn1, not bn2
        pose = self.pose_out(fc)
        touch = torch.sigmoid(self.touch_out(fc)).squeeze(1)
        return pose, touch, depth


if __name__ == "__main__":
    m = TouchPoseNet(in_channels=2, input_size=(14, 8), depth_size=(48, 72))
    pose, touch, depth = m(torch.randn(4, 2, 14, 8))
    print("pose", tuple(pose.shape), "touch", tuple(touch.shape), "depth", tuple(depth.shape))
    print("params", sum(p.numel() for p in m.parameters()))
    # Sanity check against the paper's setting (41x72x1, 4,937,345 params in Keras)
    ref = TouchPoseNet(in_channels=1, input_size=(41, 72))
    _, _, d = ref(torch.randn(2, 1, 41, 72))
    print("reference 41x72 depth", tuple(d.shape), "params", sum(p.numel() for p in ref.parameters()))
