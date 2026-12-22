"""
자세(관절) 비교에 쓰는 네트워크 모음. v1, v2 클래스는 DualPose.ipynb의 정의를 그대로 옮긴 것이다.
Depth를 함께 예측하는 v3는 depth_v3.py에 따로 있다.

    v1             기본 CNN
    v1_lstm        v1의 CNN + LSTM (최근 10프레임)
    v2             CoordConv + ResBlock
    v2_coordconv   v2에서 ResBlock을 뺀 것 (CoordConv만)
    v2_resblock    v2에서 CoordConv를 뺀 것 (ResBlock만)
    v2_pretrained  v2와 같고, ResBlock만 ImageNet 가중치에서 시작
    touchpose      TouchPose에서 관절 예측에 쓰이는 부분만

입력은 (B, 2, 14, 8), 시계열 모델(SEQUENCE_MODELS)은 (B, T, 2, 14, 8). 출력은 모두 pose (B, 63).
"""

import torch
import torch.nn as nn


class CapacitanceHandPoseNet(nn.Module):
    """v1: 합성곱 3층 + 완전연결 3층. (B, 2, 14, 8) -> (B, 63)"""

    def __init__(self):
        super(CapacitanceHandPoseNet, self).__init__()

        # Convolutional Backbone
        self.conv1 = nn.Conv2d(2, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()

        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2) # downsamples 14x8 to 7x4

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()

        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2) # downsamples 7x4 to 3x2 (pooling odd dimension drops edge pixel)

        # Fully Connected Classifier
        # Flattened shape: 128 channels * 3 * 2 = 768
        self.fc1 = nn.Linear(768, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        self.relu_fc1 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

        self.fc2 = nn.Linear(256, 128)
        self.relu_fc2 = nn.ReLU()

        # Predict 63 joint values (21 joints * 3 coords)
        self.fc3 = nn.Linear(128, 63)

    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        x = self.pool1(x)

        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.pool2(x)

        x = x.view(x.size(0), -1) # Flatten

        x = self.dropout(self.relu_fc1(self.bn_fc1(self.fc1(x))))
        x = self.relu_fc2(self.fc2(x))
        x = self.fc3(x)

        return x


class CoordConv2d(nn.Module):
    """입력에 x, y 좌표 채널(-1~1)을 붙인 뒤 합성곱한다. 접촉의 위치를 직접 알 수 있게 한다.

    (B, in_channels, H, W) -> (B, out_channels, H', W'). kwargs는 nn.Conv2d에 그대로 넘긴다.
    """

    def __init__(self, in_channels, out_channels, **kwargs):
        super(CoordConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels + 2, out_channels, **kwargs)

    def forward(self, x):
        batch_size, _, h, w = x.size()

        # Generate X and Y normalized coordinate grids
        xx = torch.arange(w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(batch_size, 1, h, w)
        yy = torch.arange(h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(batch_size, 1, h, w)

        # Normalize to [-1, 1]
        xx = xx / (w - 1) * 2 - 1
        yy = yy / (h - 1) * 2 - 1

        # Concatenate grids to the input channels
        x_coords = torch.cat([x, xx, yy], dim=1)
        return self.conv(x_coords)


class ResBlock(nn.Module):
    """입력을 출력에 더해 주는 합성곱 블록 (ResNet18의 기본 블록과 같은 구조). 모양은 바뀌지 않는다: (B, C, H, W)"""

    def __init__(self, channels):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)


class CapacitanceHandPoseNetUpgraded(nn.Module):
    """v2: v1에 CoordConv와 ResBlock을 더한 것. (B, 2, 14, 8) -> (B, 63)"""

    def __init__(self):
        super(CapacitanceHandPoseNetUpgraded, self).__init__()

        # CoordConv first: mapping 2 channels (+2 coordinate channels = 4) to 64
        self.coord_conv = CoordConv2d(2, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU()

        # Residual extraction
        self.res1 = ResBlock(64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2) # 14x8 -> 7x4

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU()
        self.res2 = ResBlock(128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2) # 7x4 -> 3x2

        # Fully Connected Regression Head
        self.fc1 = nn.Linear(128 * 3 * 2, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        self.relu_fc1 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

        self.fc2 = nn.Linear(256, 128)
        self.relu_fc2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 63)

    def forward(self, x):
        x = self.relu1(self.bn1(self.coord_conv(x)))
        x = self.pool1(self.res1(x))
        x = self.pool2(self.res2(self.relu2(self.bn2(self.conv2(x)))))

        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu_fc1(self.bn_fc1(self.fc1(x))))
        x = self.relu_fc2(self.fc2(x))
        x = self.fc3(x)
        return x


class CoordConvOnlyNet(CapacitanceHandPoseNetUpgraded):
    """v2에서 ResBlock 두 개를 뺀 것. 나머지 층은 v2와 같다. (B, 2, 14, 8) -> (B, 63)"""

    def __init__(self):
        super().__init__()
        self.res1 = nn.Identity()
        self.res2 = nn.Identity()


class ResBlockOnlyNet(CapacitanceHandPoseNetUpgraded):
    """v2에서 CoordConv를 좌표 채널이 없는 보통 합성곱으로 바꾼 것. 나머지 층은 v2와 같다. (B, 2, 14, 8) -> (B, 63)"""

    def __init__(self):
        super().__init__()
        self.coord_conv = nn.Conv2d(2, 64, kernel_size=3, padding=1)


class CapacitanceHandPoseLSTMNet(CapacitanceHandPoseNet):
    """v1의 CNN으로 프레임마다 128차원 특징을 뽑고, LSTM이 창 전체를 읽은 뒤 마지막 프레임의 자세를 답한다.

    (B, T, 2, 14, 8) -> (B, 63)
    """

    def __init__(self, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(128, hidden, batch_first=True)
        self.fc3 = nn.Linear(hidden, 63)

    def forward(self, x):  # (B, T, 2, 14, 8)
        b, t = x.shape[:2]
        x = x.flatten(0, 1)
        x = self.pool1(self.relu2(self.bn2(self.conv2(self.relu1(self.bn1(self.conv1(x)))))))
        x = self.pool2(self.relu3(self.bn3(self.conv3(x)))).flatten(1)
        x = self.dropout(self.relu_fc1(self.bn_fc1(self.fc1(x))))
        x = self.relu_fc2(self.fc2(x)).view(b, t, -1)
        return self.fc3(self.lstm(x)[0][:, -1])


def conv_relu(in_ch, out_ch):
    """Conv 3x3 + ReLU. (B, in_ch, H, W) -> (B, out_ch, H, W)"""
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), nn.ReLU(inplace=True))


class DownBlock(nn.Module):
    """TouchPose의 인코더 한 단계: (Conv + ReLU) 두 번 뒤 해상도를 절반으로. (B, in_ch, H, W) -> (B, out_ch, H/2, W/2)"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(conv_relu(in_ch, out_ch), conv_relu(out_ch, out_ch))
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        return self.pool(self.conv(x))


class TouchPosePoseNet(nn.Module):
    """TouchPose(Ahuja et al., UIST 2021)의 인코더와 관절 출력. (B, 2, 14, 8) -> (B, 63)

    https://github.com/eth-siplab/TouchPose/blob/main/src/define_model.py 를 PyTorch로 옮긴 것이다.
    원래 구조에서 관절은 첫 bottleneck에서 바로 나오므로, Depth 손실을 쓰지 않으면 U-Net 디코더와
    Depth/터치 출력은 관절 예측에 아무 영향이 없다. 그래서 뺐다.
    """

    def __init__(self):
        super().__init__()
        self.down1 = DownBlock(2, 32)  # 14x8 -> 7x4
        self.down2 = DownBlock(32, 64)  # -> 3x2
        self.down3 = DownBlock(64, 128)  # -> 1x1
        self.bottleneck1 = conv_relu(128, 256)
        self.pose_mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),  # 원본(Keras) 순서: Dense -> ReLU -> BN -> Dropout
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
        )
        self.pose_out = nn.Linear(128, 63)

    def forward(self, x):
        x = self.down3(self.down2(self.down1(x)))
        return self.pose_out(self.pose_mlp(self.bottleneck1(x)))


class CapacitanceHandPoseNetPretrained(CapacitanceHandPoseNetUpgraded):
    """v2와 구조가 완전히 같고, ResBlock 두 개만 ImageNet으로 학습한 ResNet18의 블록 가중치에서 시작한다.

    ResNet18에서 채널 수와 해상도가 그대로 유지되는 블록을 쓴다: layer1.0 (64채널), layer2.1 (128채널).
    나머지 층은 v2와 같은 무작위 초기값이고, 모든 층을 함께 학습한다.
    """

    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet18_Weights  # 이 모델을 쓸 때만 torchvision이 필요하다

        weights = ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True)
        for block, source in ((self.res1, "layer1.0."), (self.res2, "layer2.1.")):
            state = {k.removeprefix(source): v for k, v in weights.items() if k.startswith(source)}
            for conv in ("conv1", "conv2"):  # ResNet18의 conv에는 bias가 없으므로 0으로 둔다
                state[f"{conv}.bias"] = torch.zeros(len(state[f"{conv}.weight"]))
            block.load_state_dict(state)


NETWORKS = {
    "v1": CapacitanceHandPoseNet,
    "v1_lstm": CapacitanceHandPoseLSTMNet,
    "v2": CapacitanceHandPoseNetUpgraded,
    "v2_coordconv": CoordConvOnlyNet,
    "v2_resblock": ResBlockOnlyNet,
    "v2_pretrained": CapacitanceHandPoseNetPretrained,
    "touchpose": TouchPosePoseNet,
}
MODEL_NAMES = list(NETWORKS)
SEQUENCE_MODELS = ("v1_lstm",)  # 창 전체 (B, T, 2, 14, 8)를 받는 모델. 나머지는 마지막 프레임만 받는다
