"""자세 비교 모델이 공유하는 학습 로직 (손실과 지표)."""

import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from networks import NETWORKS, SEQUENCE_MODELS
from utils import adam_cosine, joint_errors_mm


class LitHandPose(pl.LightningModule):
    """networks.py의 네트워크 하나를 SmoothL1 손실로 학습하고 MPJPE를 기록한다.

    기록하는 지표: {train,val,test}_loss, {train,val,test}_mpjpe_mm, test_mpjpe_mm_run<번호>

    입력
        model_name  str    networks.NETWORKS의 이름 (예: "v1", "v1_lstm")
        lr          float  시작 학습률
        eta_min     float  마지막 학습률
        window      int    학습에 쓴 창 길이. 계산에는 쓰지 않고, 나중에 같은 길이로 평가하도록 hparams.yaml에 남긴다
    """

    def __init__(self, model_name, lr=1e-3, eta_min=1e-5, window=None):
        super().__init__()
        self.save_hyperparameters()
        self.net = NETWORKS[model_name]()
        self.test_errors = []

    def forward(self, cap):
        """cap (B, T, 2, 14, 8) -> pose (B, 63). 시계열 모델이 아니면 마지막(현재) 프레임만 쓴다."""
        return self.net(cap if self.hparams.model_name in SEQUENCE_MODELS else cap[:, -1])

    def _step(self, batch, stage):
        """배치 하나의 손실(스칼라)과 프레임별 MPJPE (B,)를 구하고 기록한다. stage는 "train", "val", "test"."""
        cap, joints, _ = batch
        pred = self(cap)
        loss = F.smooth_l1_loss(pred, joints)
        errors = joint_errors_mm(pred, joints)
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, batch_size=len(cap))
        self.log(f"{stage}_mpjpe_mm", errors.mean(), on_step=False, on_epoch=True, prog_bar=True, batch_size=len(cap))
        return loss, errors

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")[0]

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def on_test_epoch_start(self):
        self.test_errors = []

    def test_step(self, batch, batch_idx):
        _, errors = self._step(batch, "test")
        self.test_errors.append((errors.cpu(), batch[2].cpu()))

    def on_test_epoch_end(self):
        errors, runs = (torch.cat(t) for t in zip(*self.test_errors))
        for run in runs.unique().tolist():
            self.log(f"test_mpjpe_mm_run{run}", errors[runs == run].mean())

    def configure_optimizers(self):
        return adam_cosine(self)
