"""
모든 모델이 공유하는 데이터 모듈. train / val / test를 run(녹화 세션) 단위로 나눈다.

run 하나는 정지 자세 하나를 녹화한 것이다. 프레임을 무작위로 나누면 같은 자세의 거의 같은
프레임이 train과 val에 함께 들어가므로, run을 통째로 한쪽에만 넣는다.
"""

import os

import h5py
import pytorch_lightning as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from utils import BATCH_SIZE, DEPTH_NORM_SCALE, window_index

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets")

# panel 0 입력이 거의 전부 비어 있어(프레임의 100%, 98.5%) train, val, test 어디에도 쓰지 않는다.
EXCLUDED_RUNS = (19, 20)

# 고정 분할: 접촉 모양과 자세 종류별로 numpy default_rng(42)로 뽑았다 (오차가 아니라 입력과 자세만 보고 정함).
#   panel 1에 최대 3개 이상 접촉, 네 손가락 굽힘   1 2 3 24                      -> test 1개, val 1개
#   panel 1에 최대 2개 접촉, 네 손가락 굽힘        22 23                         -> test 1개
#   양면에 하나씩 접촉, 네 손가락 굽힘             5 6                           -> test 1개
#   양면에 하나씩 접촉, 검지만 폄                  7 8 9                         -> test 1개, val 1개
#   양면에 하나씩 접촉, 검지와 중지 폄             10 11 (12,13) (15,16) (17,18)  -> test 1묶음, val 1묶음
# 나머지는 train이다. run 4와 21은 관절 라벨이 심하게 흔들려 평가에 쓰지 않고 train에만 둔다.
# 바꾸더라도 SAME_POSE_RUNS의 쌍은 반드시 같은 쪽에 두어야 한다.
VAL_RUNS = (3, 8, 17, 18)
TEST_RUNS = (6, 7, 12, 13, 22, 24)

# run 평균 자세의 차이가 4 mm 미만이라 같은 자세를 다시 녹화한 것으로 보이는 쌍.
# (나머지 run은 가장 가까운 run과도 7 mm 이상 떨어져 있다.)
SAME_POSE_RUNS = ((12, 13), (15, 16), (17, 18))

WINDOW = 20  # 시계열 모델이 보는 프레임 수 (현재 프레임 포함, 과거 방향)


def check_split(all_runs, val_runs, test_runs):
    """run 분할에 실수가 없는지 검사한다. 문제가 있으면 ValueError로 멈춘다.

    검사 항목: 제외한 run을 평가에 썼는지, val과 test가 겹치는지, 데이터에 없는 run인지,
    같은 자세를 다시 녹화한 쌍(SAME_POSE_RUNS)이 서로 다른 쪽에 들어갔는지.

    입력
        all_runs             iterable[int]  데이터에 있는 run 번호 (중복 가능)
        val_runs, test_runs  iterable[int]  val, test로 쓸 run 번호. 나머지는 train으로 본다
    출력
        없음
    """
    all_runs, val_runs, test_runs = set(all_runs), set(val_runs), set(test_runs)
    if set(EXCLUDED_RUNS) & (val_runs | test_runs):
        raise ValueError(f"입력이 비어 있어 제외한 run입니다: {sorted(set(EXCLUDED_RUNS) & (val_runs | test_runs))}")
    if val_runs & test_runs:
        raise ValueError(f"val과 test에 같은 run이 있습니다: {sorted(val_runs & test_runs)}")
    if (val_runs | test_runs) - all_runs:
        raise ValueError(f"데이터에 없는 run입니다: {sorted((val_runs | test_runs) - all_runs)}")

    def side(run):
        return "val" if run in val_runs else "test" if run in test_runs else "train"

    for a, b in SAME_POSE_RUNS:
        if side(a) != side(b):
            raise ValueError(f"run {a}, {b}는 거의 같은 자세라 같은 쪽에 있어야 합니다 ({side(a)} / {side(b)})")


class HandPoseDataModule(pl.LightningDataModule):
    """h5 파일을 읽어 run 단위로 train / val / test를 나누고 배치를 만든다.

    배치 (B = 배치 크기)
        cap     (B, window, 2, 14, 8)  최근 window프레임의 정전용량. train의 최댓값으로 나눔. [:, -1]이 현재 프레임
        joints  (B, 63)                현재 프레임의 관절 정답 (unit)
        runs    (B,)                   run 번호
        depth   (B, 1, 48, 72)         현재 프레임의 Depth / DEPTH_NORM_SCALE. use_depth=True일 때만 있다

    입력
        joints      str         "raw"(프레임별 라벨) 또는 "denoised"(run 평균 라벨)
        val_runs    tuple[int]  val로 쓸 run
        test_runs   tuple[int]  test로 쓸 run. 양면 모두 신호가 있는 프레임만 쓴다
        batch_size  int         train 배치 크기
        data_dir    str         h5 파일이 있는 폴더
        use_depth   bool        Depth를 함께 읽을지 (depth_v3.py에서만 쓴다)
        window      int         cap에 담을 프레임 수
    """

    def __init__(self, joints="raw", val_runs=VAL_RUNS, test_runs=TEST_RUNS, batch_size=BATCH_SIZE, data_dir=DATA_DIR,
                 use_depth=False, window=WINDOW):
        super().__init__()
        if joints not in ("denoised", "raw"):
            raise ValueError("joints는 'denoised'(run 평균) 또는 'raw'(프레임별)여야 합니다")
        self.joints, self.batch_size, self.data_dir, self.use_depth = joints, batch_size, data_dir, use_depth
        self.val_runs, self.test_runs = tuple(val_runs), tuple(test_runs)
        self.window = window
        self.datasets = None

    def setup(self, stage=None):
        """h5를 읽어 self.datasets = {"train" | "val" | "test": TensorDataset}를 채운다. 두 번째 호출부터는 아무것도 하지 않는다."""
        if self.datasets is not None:  # 모델 네 개가 같은 데이터를 재사용
            return
        with h5py.File(os.path.join(self.data_dir, "paired_dataset_multitask.h5"), "r") as f:
            cap, joints = f["capacitance"][:], f["joints"][:]
            runs = f["run_ids"][:].astype(np.int64)
            depth = f["depth"][:] / DEPTH_NORM_SCALE if self.use_depth else None
        if self.joints == "denoised":
            with h5py.File(os.path.join(self.data_dir, "paired_dataset_denoised.h5"), "r") as f:
                if not (np.array_equal(f["run_ids"][:], runs) and np.array_equal(f["capacitance"][:], cap)):
                    raise ValueError("두 h5 파일의 프레임 순서가 다릅니다")
                joints = f["joints"][:]

        check_split(runs.tolist(), self.val_runs, self.test_runs)
        is_val, is_test = np.isin(runs, self.val_runs), np.isin(runs, self.test_runs)
        both_panels = (cap.max(axis=(2, 3)) > 0).all(axis=1)
        masks = {
            "train": ~(is_val | is_test | np.isin(runs, EXCLUDED_RUNS)),
            "val": is_val,
            "test": is_test & both_panels,  # test는 양면 모두 신호가 있는 프레임만
        }

        cap = cap / cap[masks["train"]].max()  # 정규화 기준은 train에서만 구한다
        index = window_index(runs, self.window)
        self.datasets = {
            name: TensorDataset(
                torch.from_numpy(cap[index[m]]).float(),
                torch.from_numpy(joints[m]).float().flatten(1),
                torch.from_numpy(runs[m]),
                *([torch.from_numpy(depth[m]).float()] if self.use_depth else []),
            )
            for name, m in masks.items()
        }

    def describe(self):
        """분할마다 프레임 수와 run 번호를 출력한다."""
        self.setup()
        for name, ds in self.datasets.items():
            runs = ds.tensors[2].unique().tolist()
            print(f"{name:5s}: {len(ds):6d} frames, {len(runs):2d} runs {runs}")
        print(f"제외  : run {list(EXCLUDED_RUNS)} (panel 0 입력이 비어 있음)")

    def train_dataloader(self):
        # BatchNorm이 크기 1짜리 마지막 배치에서 실패하지 않도록 drop_last
        return DataLoader(self.datasets["train"], batch_size=self.batch_size, shuffle=True, drop_last=True)

    def val_dataloader(self):
        return DataLoader(self.datasets["val"], batch_size=256)

    def test_dataloader(self):
        return DataLoader(self.datasets["test"], batch_size=256)
