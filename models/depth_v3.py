"""
v3: 정전용량으로 관절과 Depth를 함께 예측하는 모델. Depth를 얼마나 예측할 수 있는지 따로 본다.

    python depth_v3.py                                # 100 epoch
    python depth_v3.py --figures-only runs/<폴더>     # 학습 없이 그림만 다시

실행할 때마다 runs/<날짜_시각>_depth/ 폴더가 새로 생긴다.
    v3/               체크포인트와 metrics.csv
    depth_result.csv  Depth 오차. 입력을 보지 않는 기준선(mean_depth)과 함께 적는다
    depth/*.png       test run마다 몇 프레임씩, 정답과 예측 Depth

학습 설정과 데이터 분할은 compare_models.py와 같다. 다만 가중치는 val Depth 오차가 가장 낮은 epoch의 것을 쓴다.
"""

import argparse
import os

import pandas as pd
import pytorch_lightning as pl
import torch.nn as nn
import torch.nn.functional as F

from datamodule import HandPoseDataModule
from networks import CoordConv2d, ResBlock
from utils import (EPOCHS, ETA_MIN, FRAMES_PER_RUN, LEARNING_RATE, RUNS_DIR, adam_cosine, depth_errors_mm, fit_and_test,
                   joint_errors_mm, load_best, new_run_dir, save_depth_figures)

DEPTH_WEIGHT = 1.0  # 전체 손실 = 관절 손실 + DEPTH_WEIGHT x Depth 손실


class CapacitanceHandPoseDepthNet(nn.Module):
    """v3: v2의 인코더에 관절 출력과 Depth 디코더를 붙인 것. DualPose.ipynb의 정의를 그대로 옮겼다.

    (B, 2, 14, 8) -> pose (B, 63), depth (B, 1, 48, 72)
    """

    def __init__(self):
        super(CapacitanceHandPoseDepthNet, self).__init__()

        # --- Shared Convolutional Encoder ---
        self.coord_conv = CoordConv2d(2, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU()
        self.res1 = ResBlock(64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2) # 14x8 -> 7x4

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU()
        self.res2 = ResBlock(128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2) # 7x4 -> 3x2

        # Shared bottleneck size: 128 * 3 * 2 = 768

        # --- Head 1: Pose Regression Head ---
        self.fc1 = nn.Linear(768, 256)
        self.bn_fc1 = nn.BatchNorm1d(256)
        self.relu_fc1 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

        self.fc2 = nn.Linear(256, 128)
        self.relu_fc2 = nn.ReLU()
        self.fc_pose_out = nn.Linear(128, 63)

        # --- Head 2: Depth Reconstruction Decoder Head ---
        # Project 768 flat features to 64 channels of 6x9 resolution
        self.depth_fc = nn.Linear(768, 64 * 6 * 9)
        self.depth_bn_fc = nn.BatchNorm1d(64 * 6 * 9)
        self.depth_relu_fc = nn.ReLU()

        # Upsampling levels: 6x9 -> 12x18 -> 24x36 -> 48x72
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.bn_dec1 = nn.BatchNorm2d(32)
        self.relu_dec1 = nn.ReLU()

        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2 = nn.Conv2d(32, 16, kernel_size=3, padding=1)
        self.bn_dec2 = nn.BatchNorm2d(16)
        self.relu_dec2 = nn.ReLU()

        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec3 = nn.Conv2d(16, 8, kernel_size=3, padding=1)
        self.bn_dec3 = nn.BatchNorm2d(8)
        self.relu_dec3 = nn.ReLU()

        self.dec_out = nn.Conv2d(8, 1, kernel_size=3, padding=1)
        self.relu_out = nn.ReLU() # Depth maps are strictly non-negative

    def forward(self, x):
        # Encoder
        x = self.relu1(self.bn1(self.coord_conv(x)))
        x = self.pool1(self.res1(x))
        x = self.pool2(self.res2(self.relu2(self.bn2(self.conv2(x)))))

        feat = x.view(x.size(0), -1)

        # Pose prediction
        pose = self.dropout(self.relu_fc1(self.bn_fc1(self.fc1(feat))))
        pose = self.relu_fc2(self.fc2(pose))
        pose = self.fc_pose_out(pose)

        # Depth reconstruction
        depth_feat = self.depth_relu_fc(self.depth_bn_fc(self.depth_fc(feat)))
        depth_feat = depth_feat.view(-1, 64, 6, 9)

        d = self.relu_dec1(self.bn_dec1(self.dec1(self.up1(depth_feat))))
        d = self.relu_dec2(self.bn_dec2(self.dec2(self.up2(d))))
        d = self.relu_dec3(self.bn_dec3(self.dec3(self.up3(d))))
        depth = self.relu_out(self.dec_out(d))

        return pose, depth


class LitDepth(pl.LightningModule):
    """v3를 관절과 Depth의 SmoothL1 손실로 함께 학습한다.

    기록하는 지표 ({train,val,test}_ 접두사): loss, depth_mm(전체 화소), depth_valid_mm(정답이 있는 화소), mpjpe_mm

    입력
        lr, eta_min   float  시작 학습률과 마지막 학습률
        depth_weight  float  Depth 손실의 비중
    """

    def __init__(self, lr=1e-3, eta_min=1e-5, depth_weight=1.0):
        super().__init__()
        self.save_hyperparameters()
        self.net = CapacitanceHandPoseDepthNet()

    def forward(self, cap):
        """cap (B, T, 2, 14, 8) -> pose (B, 63), depth (B, 1, 48, 72). 마지막(현재) 프레임만 쓴다."""
        return self.net(cap[:, -1])

    def _step(self, batch, stage):
        """배치 하나의 손실(스칼라)을 구하고 지표를 기록한다. stage는 "train", "val", "test"."""
        cap, joints, _, depth = batch
        pred_pose, pred_depth = self(cap)
        loss = F.smooth_l1_loss(pred_pose, joints) + self.hparams.depth_weight * F.smooth_l1_loss(pred_depth, depth)
        all_pixels, valid_pixels = depth_errors_mm(pred_depth, depth)
        self.log_dict({
            f"{stage}_loss": loss,
            f"{stage}_depth_mm": all_pixels.mean(),
            f"{stage}_depth_valid_mm": valid_pixels.mean(),
            f"{stage}_mpjpe_mm": joint_errors_mm(pred_pose, joints).mean(),
        }, on_step=False, on_epoch=True, batch_size=len(cap))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def configure_optimizers(self):
        return adam_cosine(self)


def mean_depth_baseline(dm):
    """입력을 보지 않고 항상 train 평균 Depth만 답하는 기준선의 오차를 구한다.

    입력  dm    HandPoseDataModule  use_depth=True로 만든 것
    출력  dict  depth_result.csv의 한 행
    """
    dm.setup()
    mean = dm.datasets["train"].tensors[3].mean(dim=0, keepdim=True)
    row = {"model": "mean_depth", "params": 0}
    for stage, column in (("val", "best_val_depth_mm"), ("test", "test_depth_mm")):
        depth = dm.datasets[stage].tensors[3]
        all_pixels, valid_pixels = depth_errors_mm(mean.expand_as(depth), depth)
        row[column] = all_pixels.mean().item()
        if stage == "test":
            row["test_depth_valid_mm"] = valid_pixels.mean().item()
    return row


def train_depth(epochs=EPOCHS, joints="raw", progress=True, frames_per_run=FRAMES_PER_RUN, root=RUNS_DIR):
    """v3를 학습하고 Depth 오차표와 비교 그림을 새 실행 폴더에 저장한다.

    입력
        epochs          int   학습 epoch 수
        joints          str   함께 학습하는 관절 라벨. "raw" 또는 "denoised"
        progress        bool  진행 막대를 보일지
        frames_per_run  int   test run 하나당 그림으로 저장할 프레임 수
        root            str   실행 폴더를 만들 위치
    출력
        DataFrame       depth_result.csv와 같은 표
    """
    run_dir = new_run_dir("depth", root)
    print("저장 폴더:", run_dir)
    dm = HandPoseDataModule(joints=joints, use_depth=True)
    dm.describe()
    row = fit_and_test(lambda: LitDepth(LEARNING_RATE, ETA_MIN, DEPTH_WEIGHT),
                       dm, run_dir, "v3", "val_depth_mm", epochs, progress)
    table = pd.DataFrame([mean_depth_baseline(dm), row])
    table.to_csv(os.path.join(run_dir, "depth_result.csv"), index=False)
    save_depth_figures(load_best(LitDepth, run_dir, "v3"), dm, run_dir, frames_per_run)
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--joints", choices=["raw", "denoised"], default="raw", help="함께 학습하는 관절 라벨")
    p.add_argument("--out", default=RUNS_DIR, help="실행 폴더를 만들 위치")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--frames-per-run", type=int, default=FRAMES_PER_RUN, help="test run 하나당 그림으로 저장할 프레임 수")
    p.add_argument("--figures-only", metavar="FOLDER", help="학습하지 않고 이 실행 폴더의 Depth 그림만 다시 만든다")
    a = p.parse_args()
    if a.frames_per_run < 1:
        p.error("--frames-per-run은 1 이상이어야 합니다")
    if a.figures_only:
        data = HandPoseDataModule(use_depth=True)
        print("Depth 그림:", save_depth_figures(load_best(LitDepth, a.figures_only, "v3"), data, a.figures_only, a.frames_per_run))
    else:
        print(train_depth(a.epochs, a.joints, not a.no_progress, a.frames_per_run, a.out).round(2).to_string(index=False))
