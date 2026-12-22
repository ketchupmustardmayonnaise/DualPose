"""
학습, 평가, 표, 그림에 쓰는 공용 함수 모음.

    1. 공통 설정        모든 모델에 똑같이 적용되는 학습 설정과 상수
    2. 데이터           window_index
    3. 오차 계산        joint_errors_mm, hand_angles, angle_errors, depth_errors_mm
    4. 학습과 저장      new_run_dir, adam_cosine, fit_and_test, load_best, model_window, collect_results, predict_test
    5. 표               save_angle_tables, save_finger_table
    6. 그림             figure_dir, pick_frames, plot_summary, plot_learning_curves, plot_finger_errors,
                        draw_hand, save_joint_figures, save_depth_figures

자주 나오는 자료의 모양 (N = 프레임 수)
    cap     (N, T, 2, 14, 8)   최근 T프레임의 정전용량. [:, -1]이 현재 프레임, 2 = panel 0과 1. 약 0~1로 정규화
    pose    (N, 63)            21개 관절의 (x, y, z)를 이어 붙인 것. 단위는 unit (아래 UNIT_MM 참고)
    runs    (N,)               프레임이 속한 run 번호
    preds   dict               {모델 이름: pose}. test 프레임 전체에 대한 예측

관절 번호(MediaPipe 순서): 0 손목, 1~4 엄지, 5~8 검지, 9~12 중지, 13~16 약지, 17~20 소지 (뿌리 -> 손끝)
좌표축: X = 손목 -> 손끝, Y = 손바닥 쪽(굽히면 커짐), Z = 소지 -> 검지 (전처리에서 1.8배 늘어나 있음)
"""

import glob
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

# ============================================================ 1. 공통 설정

EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
ETA_MIN = 1e-5  # cosine 스케줄러가 마지막 epoch에 도달하는 학습률
SEED = 42

FRAMES_PER_RUN = 5  # 그림으로 저장할 프레임 수 (test run 하나당)
RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")

UNIT_MM = 36.0878  # 1 unit을 mm로 바꾸는 값. 모든 사람의 손바닥 길이를 87.5 mm로 가정한 근사치다
Z_STRETCH = 1.8  # 전처리에서 Z축에 곱한 값. 각도와 그림에서는 이 값으로 나눠 실제 손 비율로 되돌린다
DEPTH_NORM_SCALE = 500.0  # Depth(mm)를 이 값으로 나눠 약 0~1로 만든다

# 손가락 이름 -> (손목에서 손끝까지의 관절 번호, 각도를 재는 가운데 관절 세 개의 이름)
FINGERS = {
    "thumb": ([0, 1, 2, 3, 4], ("CMC", "MCP", "IP")),
    "index": ([0, 5, 6, 7, 8], ("MCP", "PIP", "DIP")),
    "middle": ([0, 9, 10, 11, 12], ("MCP", "PIP", "DIP")),
    "ring": ([0, 13, 14, 15, 16], ("MCP", "PIP", "DIP")),
    "pinky": ([0, 17, 18, 19, 20], ("MCP", "PIP", "DIP")),
}

# 그림 설정. 모델마다 색을 고정해, 일부 모델만 돌려도 같은 모델은 같은 색으로 나온다
COLORS = {
    "v1": "#257de0",
    "v1_lstm": "#f47230",
    "v2": "#00b894",
    "v2_pretrained": "#f2a600",
    "touchpose": "#ee7fac",
    "v2_coordconv": "#008a17",
    "v2_resblock": "#6a4ce2",
    "v1_lstm_20frames": "#b3261e",
}
SPARE_COLORS = ["#5f6b7a", "#8d5a2b", "#00a3b4", "#a8a200"]  # 위에 없는 이름의 폴더에 차례로 쓴다
TRUTH_COLOR, PRED_COLOR = "#8a8a8a", "#257de0"
# 손을 그릴 때 이어 그리는 관절 순서: 손가락 다섯 개와 손바닥 윤곽
CHAINS = [[0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20], [0, 5, 9, 13, 17, 0]]
VIEWS = (("Palm view", 2), ("Side view", 1))  # (이름, 가로축으로 쓸 좌표). 세로축은 둘 다 X


# ============================================================ 2. 데이터


def window_index(runs, window):
    """프레임마다 시계열 창에 들어갈 프레임 번호를 만든다 (1프레임씩 미는 sliding window).

    i번째 프레임의 창은 [i-window+1, ..., i]이다. run의 처음처럼 앞이 모자라면 그 run의 첫 프레임을
    반복해 채운다. 그래서 창이 다른 run으로 넘어가지 않고, 창의 개수는 프레임 수와 같다.

    입력
        runs    np.ndarray (N,)  프레임별 run 번호. 같은 run의 프레임이 이어져 있어야 한다
        window  int              창 크기 (현재 프레임 포함)
    출력
        np.ndarray (N, window)   프레임 번호. cap[출력]으로 (N, window, ...) 창을 얻는다
    오류
        ValueError  같은 run의 프레임이 떨어져 있을 때
    """
    starts = np.flatnonzero(np.r_[True, runs[1:] != runs[:-1]])
    if len(starts) != len(np.unique(runs)):
        raise ValueError("같은 run의 프레임이 이어져 있지 않아 시계열 창을 만들 수 없습니다")
    run_start = np.repeat(starts, np.diff(np.r_[starts, len(runs)]))
    index = np.arange(len(runs))[:, None] + np.arange(-window + 1, 1)
    return np.maximum(index, run_start[:, None])


# ============================================================ 3. 오차 계산


def joint_errors_mm(pred, target):
    """프레임별 MPJPE. 21개 관절의 예측과 정답 사이 3D 거리를 평균한다.

    정렬(Procrustes)이나 Z축 보정 없이, 데이터셋 좌표에서 그대로 잰다.

    입력
        pred, target  Tensor (N, 63)  예측과 정답 pose (unit)
    출력
        Tensor (N,)                   프레임별 MPJPE (mm)
    """
    return (pred.view(-1, 21, 3) - target.view(-1, 21, 3)).norm(dim=2).mean(dim=1) * UNIT_MM


def hand_angles(pose):
    """손가락 각도를 구한다. Z축 1.8배를 되돌린 실제 손 비율에서 계산한다.

    관절 각도  이어진 두 뼈 사이의 각도. 곧게 펴면 0도이고 굽힐수록 커진다.
               EchoWrist(CHI '24)의 MJAE와 같은 정의다.
    pitch      손가락 첫 마디가 손바닥 평면에서 굽은 각도.
    yaw        손가락 첫 마디가 손바닥 평면 안에서 옆으로 벌어진 각도. 검지 쪽이 +.
    첫 마디는 엄지는 MCP->IP, 나머지는 MCP->PIP이다.

    입력
        pose   Tensor (N, 63)  관절 좌표 (unit)
    출력 (모두 도, degree)
        joint  Tensor (N, 15)  관절 각도. 엄지 3개, 검지 3개, ... 소지 3개 순서 (FINGERS와 같음)
        pitch  Tensor (N, 5)   엄지 ~ 소지
        yaw    Tensor (N, 5)   엄지 ~ 소지
    """
    hand = pose.reshape(-1, 21, 3).double().clone()
    hand[..., 2] /= Z_STRETCH
    chains = hand[:, [chain for chain, _ in FINGERS.values()]]  # (N, 손가락 5, 관절 5, 3)
    bones = chains[:, :, 1:] - chains[:, :, :-1]  # (N, 손가락 5, 뼈 4, 3)
    a, b = bones[:, :, :-1], bones[:, :, 1:]
    # acos보다 0도, 180도 근처에서 정확한 atan2를 쓴다
    joint = torch.atan2(torch.linalg.cross(a, b, dim=-1).norm(dim=-1), (a * b).sum(dim=-1)).flatten(1)
    first = torch.cat([bones[:, :1, 2], bones[:, 1:, 1]], dim=1)
    pitch = torch.atan2(first[..., 1], first[..., [0, 2]].norm(dim=-1))
    yaw = torch.atan2(first[..., 2], first[..., 0])
    return tuple(torch.rad2deg(t) for t in (joint, pitch, yaw))


def angle_errors(pred, target):
    """손가락 각도의 절대 오차. 각도의 정의는 hand_angles를 따른다.

    입력
        pred, target  Tensor (N, 63)  예측과 정답 pose (unit)
    출력 (모두 도, degree)
        joint  Tensor (N, 15)  관절 각도 오차
        pitch  Tensor (N, 5)   pitch 오차
        yaw    Tensor (N, 5)   yaw 오차. 359도와 1도의 차이는 2도로 계산한다
    """
    (joint_p, pitch_p, yaw_p), (joint_t, pitch_t, yaw_t) = hand_angles(pred), hand_angles(target)
    yaw = (yaw_p - yaw_t).abs()
    return (joint_p - joint_t).abs(), (pitch_p - pitch_t).abs(), torch.minimum(yaw, 360 - yaw)


def depth_errors_mm(pred, target):
    """프레임별 Depth 평균 절대 오차.

    입력
        pred, target  Tensor (N, 1, 48, 72)  예측과 정답 Depth (DEPTH_NORM_SCALE로 나눈 값)
    출력
        all_pixels    Tensor (N,)  모든 화소의 평균 오차 (mm)
        valid_pixels  Tensor (N,)  정답이 있는(0이 아닌) 화소만의 평균 오차 (mm)
    """
    error = (pred - target).abs().flatten(1) * DEPTH_NORM_SCALE
    valid = (target > 0).flatten(1)
    return error.mean(dim=1), (error * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)


# ============================================================ 4. 학습과 저장


def new_run_dir(label, root=RUNS_DIR):
    """실행 결과를 담을 새 폴더 <root>/<날짜_시각>_<label>을 만든다.

    입력
        label  str  폴더 이름 끝에 붙일 말 (예: "raw", "depth")
        root   str  폴더를 만들 위치
    출력
        str         만든 폴더의 경로
    """
    path = os.path.join(root, f"{datetime.now():%Y-%m-%d_%H%M%S}_{label}")
    os.makedirs(path)
    return path


def adam_cosine(module):
    """모든 모델이 똑같이 쓰는 optimizer(Adam)와 학습률 스케줄러(cosine)를 만든다.

    입력
        module  LightningModule  hparams.lr(시작 학습률)과 hparams.eta_min(마지막 학습률)이 있어야 한다
    출력
        dict    Lightning의 configure_optimizers가 돌려줘야 하는 형식. 학습률은 epoch마다 바뀐다
    """
    optimizer = torch.optim.Adam(module.parameters(), lr=module.hparams.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=module.trainer.max_epochs, eta_min=module.hparams.eta_min
    )
    return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


def fit_and_test(make_model, dm, run_dir, name, monitor, epochs=EPOCHS, progress=True):
    """모델 하나를 학습하고, val 성능이 가장 좋았던 epoch의 가중치로 test한다.

    <run_dir>/<name>/에 best-epoch=<번호>.ckpt, metrics.csv, hparams.yaml이 저장된다.

    입력
        make_model  function             인자 없이 LightningModule을 만드는 함수. 시드를 고정한 뒤에 호출한다
        dm          LightningDataModule  학습, 검증, 평가 데이터
        run_dir     str                  실행 폴더 (new_run_dir의 출력)
        name        str                  모델 이름. 하위 폴더 이름이 된다
        monitor     str                  가장 낮은 epoch을 고를 val 지표 (예: "val_mpjpe_mm")
        epochs      int                  학습 epoch 수
        progress    bool                 진행 막대를 보일지
    출력
        dict  비교표의 한 행: model, params(파라미터 수), best_epoch(1부터 셈), best_<monitor>,
              그리고 모델이 기록한 test 지표들
    """
    pl.seed_everything(SEED, workers=True)
    model = make_model()
    logger = CSVLogger(run_dir, name="", version=name)
    checkpoint = ModelCheckpoint(dirpath=logger.log_dir, filename="best-{epoch}", monitor=monitor, mode="min")
    trainer = pl.Trainer(
        max_epochs=epochs, accelerator="auto", devices=1, logger=logger, callbacks=[checkpoint],
        enable_progress_bar=progress, enable_model_summary=False, num_sanity_val_steps=0, log_every_n_steps=50,
    )
    trainer.fit(model, datamodule=dm)
    test = trainer.test(model, datamodule=dm, ckpt_path=checkpoint.best_model_path, verbose=False)[0]
    return {
        "model": name,
        "params": sum(p.numel() for p in model.parameters()),
        "best_epoch": int(checkpoint.best_model_path.rsplit("epoch=", 1)[1].split(".")[0]) + 1,
        f"best_{monitor}": checkpoint.best_model_score.item(),
        **test,
    }


def load_best(lit_class, run_dir, name):
    """fit_and_test가 저장한, 가장 좋았던 가중치를 불러온다.

    입력
        lit_class  LightningModule 클래스  학습할 때 쓴 클래스 (LitHandPose 또는 LitDepth)
        run_dir    str                     실행 폴더
        name       str                     모델 이름
    출력
        LightningModule  CPU에 올린 평가 모드(eval) 모델
    오류
        FileNotFoundError  체크포인트가 없거나 둘 이상일 때
    """
    folder = os.path.join(run_dir, name)
    found = glob.glob(os.path.join(glob.escape(folder), "best-*.ckpt"))
    if len(found) != 1:
        raise FileNotFoundError(f"{folder}에 best-*.ckpt가 정확히 1개 있어야 합니다 (현재 {len(found)}개)")
    return lit_class.load_from_checkpoint(found[0], map_location="cpu").eval()


def model_window(run_dir, name):
    """저장된 모델이 학습 때 본 창 길이(프레임 수)를 찾는다.

    hparams.yaml의 window를 쓴다. 이 값을 기록하기 전에 학습한 모델은 폴더 이름의 "_20frames" 같은
    표시를 읽고, 그것도 없으면 당시 기본값인 10으로 본다.

    입력
        run_dir  str  실행 폴더
        name     str  모델 폴더 이름
    출력
        int           창 길이
    """
    with open(os.path.join(run_dir, name, "hparams.yaml"), encoding="utf-8") as f:
        window = yaml.safe_load(f).get("window")
    named = re.search(r"_(\d+)frames", name)
    return window or (int(named[1]) if named else 10)


def collect_results(run_dir):
    """실행 폴더 안에 실제로 있는 모델들로 비교표를 만든다. 다른 실행에서 옮겨 온 모델 폴더도 포함된다.

    best-*.ckpt가 있는 하위 폴더를 모델로 보고, 폴더 이름을 모델 이름으로 쓴다.

    입력
        run_dir    str  실행 폴더
    출력
        DataFrame  모델마다 한 행: model, window, best_epoch(1부터 셈), best_val_mpjpe_mm, test 지표들.
                   v1, v1_lstm, v2, ... 순서이고, 처음 보는 이름은 뒤에 붙는다
    """
    names = [os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(glob.escape(run_dir), "*", "best-*.ckpt"))]
    if not names:
        raise FileNotFoundError(f"{run_dir}에 학습한 모델 폴더가 없습니다")
    for name in sorted(set(names) - set(COLORS)):
        COLORS[name] = SPARE_COLORS.pop(0) if SPARE_COLORS else "#8a8a8a"
    order = ["v1", "v1_lstm", "v1_lstm_20frames", "v2", "v2_coordconv", "v2_resblock", "v2_pretrained", "touchpose"]
    rows = []
    for name in sorted(names, key=lambda n: (order.index(n) if n in order else len(order), n)):
        log = pd.read_csv(os.path.join(run_dir, name, "metrics.csv"))
        best = log.loc[log["val_mpjpe_mm"].idxmin()]
        test = log.dropna(subset=["test_mpjpe_mm"]).iloc[-1].filter(like="test_")
        rows.append({"model": name, "window": model_window(run_dir, name), "best_epoch": int(best["epoch"]) + 1,
                     "best_val_mpjpe_mm": best["val_mpjpe_mm"], **test})
    return pd.DataFrame(rows)


@torch.no_grad()
def predict_test(lit_class, table, dm, run_dir):
    """비교표에 있는 모든 모델로 test 프레임 전체를 예측한다.

    예측으로 다시 계산한 MPJPE가 비교표와 다르면(0.05 mm 초과) 멈춘다. 학습 때와 다른 라벨이나 분할로
    표와 그림을 만드는 실수를 막기 위해서다.

    입력
        lit_class  LightningModule 클래스  LitHandPose
        table      DataFrame               비교표. model과 test_mpjpe_mm 열을 쓴다
        dm         HandPoseDataModule      학습 때와 같은 설정이어야 한다
        run_dir    str                     체크포인트가 있는 실행 폴더
    출력
        dict       {모델 이름: Tensor (N, 63)}. 순서는 비교표와 같다

    모델마다 학습 때와 같은 창 길이(model_window)만큼만 잘라 넣으므로, dm의 window는 그중 가장 긴 것 이상이어야 한다.
    """
    dm.setup()
    cap, joints, _ = dm.datasets["test"].tensors
    preds = {}
    for _, row in table.iterrows():
        name = row["model"]
        net = load_best(lit_class, run_dir, name)
        window = model_window(run_dir, name)
        if window > cap.shape[1]:
            raise ValueError(f"{name}은 {window}프레임이 필요한데 데이터의 창은 {cap.shape[1]}프레임입니다")
        pred = torch.cat([net(batch) for batch in cap[:, -window:].split(256)])
        mpjpe = joint_errors_mm(pred, joints).mean().item()
        if abs(mpjpe - row["test_mpjpe_mm"]) > 0.05:
            raise ValueError(
                f"{name}: 다시 계산한 test MPJPE({mpjpe:.2f} mm)가 비교표({row['test_mpjpe_mm']:.2f} mm)와 다릅니다. "
                "학습 때와 같은 --joints와 데이터 분할인지 확인하세요."
            )
        preds[name] = pred
    return preds


# ============================================================ 5. 표


def save_angle_tables(preds, dm, run_dir):
    """손가락 각도 오차를 두 개의 표로 저장한다. 값은 test 프레임 평균이고 단위는 도(degree)다.

    <run_dir>/angles.csv           모델별 요약: 관절 각도, pitch, yaw 평균과 손가락별, run별 관절 각도
    <run_dir>/angles_by_joint.csv  관절별 상세: 관절 각도 15개, pitch 5개, yaw 5개 (행) x 모델 (열)

    입력
        preds    dict                predict_test의 출력
        dm       HandPoseDataModule  정답을 읽는다
        run_dir  str                 저장할 실행 폴더
    출력
        DataFrame  angles.csv와 같은 요약표
    """
    _, joints, runs = dm.datasets["test"].tensors
    summary, detail = [], {}
    for name, pred in preds.items():
        joint, pitch, yaw = angle_errors(pred, joints)
        summary.append({
            "model": name,
            "joint_angle_deg": joint.mean().item(),
            "pitch_deg": pitch.mean().item(),
            "yaw_deg": yaw.mean().item(),
            **{f"joint_angle_{f}": joint[:, 3 * i:3 * i + 3].mean().item() for i, f in enumerate(FINGERS)},
            **{f"joint_angle_run{r}": joint[runs == r].mean().item() for r in runs.unique().tolist()},
        })
        detail[name] = [*joint.mean(dim=0).tolist(), *pitch.mean(dim=0).tolist(), *yaw.mean(dim=0).tolist()]
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(run_dir, "angles.csv"), index=False)
    names = [f"{finger}_{joint}" for finger, (_, joint_names) in FINGERS.items() for joint in joint_names]
    names += [f"{f}_pitch" for f in FINGERS] + [f"{f}_yaw" for f in FINGERS]
    pd.DataFrame(detail, index=pd.Index(names, name="angle")).to_csv(os.path.join(run_dir, "angles_by_joint.csv"))
    return summary


def save_finger_table(preds, dm, run_dir):
    """엄지부터 소지까지 손가락별 오차를 <run_dir>/fingers.csv로 저장한다.

    입력
        preds    dict                predict_test의 출력
        dm       HandPoseDataModule  정답을 읽는다
        run_dir  str                 저장할 실행 폴더
    출력
        DataFrame  (모델 x 손가락)마다 한 행
            finger, model    손가락과 모델 이름
            mpjpe_mm         그 손가락 관절 4개(뿌리~손끝, 손목 제외)의 평균 거리 오차
            joint_angle_deg  그 손가락 관절 각도 3개의 평균 오차
            pitch_deg, yaw_deg
    """
    joints = dm.datasets["test"].tensors[1]
    rows = []
    for name, pred in preds.items():
        distance = (pred - joints).view(-1, 21, 3).norm(dim=2).mean(dim=0) * UNIT_MM
        angle, pitch, yaw = (e.mean(dim=0) for e in angle_errors(pred, joints))
        for i, (finger, (chain, _)) in enumerate(FINGERS.items()):
            rows.append({
                "finger": finger,
                "model": name,
                "mpjpe_mm": distance[chain[1:]].mean().item(),
                "joint_angle_deg": angle[3 * i:3 * i + 3].mean().item(),
                "pitch_deg": pitch[i].item(),
                "yaw_deg": yaw[i].item(),
            })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(run_dir, "fingers.csv"), index=False)
    return table


# ============================================================ 6. 그림


def figure_dir(run_dir, name):
    """프레임별 그림을 담을 폴더를 준비한다. 이전에 저장한 그림(run*_frame*.png)은 지워 새 그림과 섞이지 않게 한다.

    입력
        run_dir  str  실행 폴더
        name     str  그림 폴더 이름 (예: "joints", "depth")
    출력
        str           그림 폴더의 경로
    """
    folder = os.path.join(run_dir, name)
    os.makedirs(folder, exist_ok=True)
    for old in glob.glob(os.path.join(glob.escape(folder), "run*_frame*.png")):
        os.remove(old)
    return folder


def pick_frames(runs, per_run):
    """그림으로 그릴 프레임을 고른다. run을 똑같은 길이의 구간으로 나눠 각 구간의 가운데 프레임을 쓴다.

    입력
        runs     Tensor (N,)  프레임별 run 번호
        per_run  int          run 하나에서 고를 프레임 수. run이 더 짧으면 있는 만큼만 고른다
    출력 (하나씩 yield)
        run      int  run 번호
        order    int  그 run 안에서 몇 번째 프레임인지 (1부터)
        length   int  그 run의 프레임 수
        i        int  runs 전체에서의 프레임 번호 (0부터)
    """
    for run in runs.unique().tolist():
        frames = np.flatnonzero(runs.numpy() == run)
        count = min(per_run, len(frames))
        for k in ((np.arange(count) + 0.5) * len(frames) / count).astype(int):
            yield run, k + 1, len(frames), frames[k]


def plot_summary(table, run_dir):
    """모델별 평균 MPJPE(왼쪽)와 평균 관절 각도 오차(오른쪽)를 막대그래프로 그려 <run_dir>/summary.png로 저장한다.

    입력
        table    DataFrame  model, test_mpjpe_mm(mm), joint_angle_deg(도) 열이 있는 표
        run_dir  str        저장할 실행 폴더
    출력
        없음
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(table) + 1.6), sharey=True)
    for ax, column, title in ((axes[0], "test_mpjpe_mm", "MPJPE (mm)"),
                              (axes[1], "joint_angle_deg", "Mean joint angle error (deg)")):
        bars = ax.barh(table["model"], table[column], color=[COLORS[m] for m in table["model"]], height=0.65)
        ax.bar_label(bars, fmt="%.1f", padding=4)
        ax.set_title(title, loc="left")
        ax.margins(x=0.1)
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("Test error by model (lower is better)")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "summary.png"), dpi=150)
    plt.close(fig)


def plot_learning_curves(names, run_dir):
    """모델들의 epoch별 train, val MPJPE를 <run_dir>/comparison.png로 저장한다.

    입력
        names    list[str]  그릴 모델 이름. <run_dir>/<이름>/metrics.csv를 읽는다
        run_dir  str        실행 폴더
    출력
        Figure   matplotlib 그림 (노트북에서 바로 볼 수 있게 닫지 않고 돌려준다)
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for name in names:
        log = pd.read_csv(os.path.join(run_dir, name, "metrics.csv"))
        for ax, stage in zip(axes, ("train", "val")):
            curve = log.dropna(subset=[f"{stage}_mpjpe_mm"])
            ax.plot(curve["epoch"] + 1, curve[f"{stage}_mpjpe_mm"], label=name, color=COLORS[name])
    for ax, title in zip(axes, ("Train", "Validation (unseen runs)")):
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("MPJPE (mm)")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "comparison.png"), dpi=150)
    return fig


def plot_finger_errors(table, run_dir):
    """손가락별 MPJPE(위)와 관절 각도 오차(아래)를 막대그래프로 그려 <run_dir>/fingers.png로 저장한다.

    입력
        table    DataFrame  save_finger_table의 출력
        run_dir  str        저장할 실행 폴더
    출력
        없음
    """
    models = list(table["model"].unique())
    fig, axes = plt.subplots(2, 1, figsize=(max(11, 2.4 * len(models)), 8))
    for ax, column, title in ((axes[0], "mpjpe_mm", "MPJPE by finger (mm)"),
                              (axes[1], "joint_angle_deg", "Joint angle error by finger (deg)")):
        wide = table.pivot(index="finger", columns="model", values=column).loc[list(FINGERS), models]
        wide.plot.bar(ax=ax, color=[COLORS[m] for m in wide], width=0.82, edgecolor="white", rot=0, legend=False)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.0f", fontsize=8, padding=1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(models), frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(run_dir, "fingers.png"), dpi=130)
    plt.close(fig)


def draw_hand(ax, hand, axis, color, label):
    """손 하나를 한 방향에서 본 2D 뼈대로 그린다. 세로축은 X(손목 -> 손끝)이다.

    입력
        ax     Axes             그릴 자리
        hand   ndarray (21, 3)  관절 좌표
        axis   int              가로축으로 쓸 좌표. 2 = Z(손바닥에서 본 모습), 1 = Y(옆에서 본 모습)
        color  str              선과 점의 색
        label  str              범례에 쓸 이름
    출력
        없음 (ax에 그린다)
    """
    for i, chain in enumerate(CHAINS):
        ax.plot(hand[chain, axis], hand[chain, 0], "-o", color=color, lw=2, ms=4, label=label if i == 0 else None)


def save_joint_figures(preds, dm, run_dir, frames_per_run):
    """고른 test 프레임마다 입력과 관절을 한 장에 그려 <run_dir>/joints/run<번호>_frame<순서>.png로 저장한다.

    첫 열은 현재 프레임의 입력(위 panel 0, 아래 panel 1)이고, 나머지 열은 모델별 결과다.
    위는 손바닥에서, 아래는 옆에서 본 모습이며 회색이 정답, 파란색이 예측이다.
    손은 Z축 1.8배를 되돌린 비율로 그리지만, 제목의 오차(mm)는 비교표와 같은 좌표로 계산한다.

    입력
        preds           dict                predict_test의 출력
        dm              HandPoseDataModule  입력과 정답을 읽는다
        run_dir         str                 저장할 실행 폴더
        frames_per_run  int                 test run 하나당 그릴 프레임 수
    출력
        str             그림 폴더의 경로
    """
    cap, joints, runs = dm.datasets["test"].tensors
    hands = torch.stack([joints, *preds.values()]).view(len(preds) + 1, -1, 21, 3).numpy().copy()  # 0번이 정답
    errors = {name: joint_errors_mm(pred, joints) for name, pred in preds.items()}
    hands[..., 2] /= Z_STRETCH

    folder = figure_dir(run_dir, "joints")
    for run, order, length, i in pick_frames(runs, frames_per_run):
        shown = hands[:, i]
        low, high = shown.min(axis=(0, 1)) - 0.2, shown.max(axis=(0, 1)) + 0.2  # 한 장 안에서는 모든 칸의 범위가 같다
        fig, axes = plt.subplots(2, len(preds) + 1, figsize=(3.2 * (len(preds) + 1), 8))
        for panel, ax in enumerate(axes[:, 0]):  # 색 기준은 모든 그림에서 같다 (1 = train에서 가장 큰 값)
            image = ax.imshow(cap[i, -1, panel], cmap="viridis", vmin=0, vmax=1)
            ax.set(title=f"Input: panel {panel}", xticks=[], yticks=[])
            fig.colorbar(image, ax=ax, fraction=0.08, pad=0.04)
        for col, name in enumerate(preds, start=1):
            for ax, (title, axis) in zip(axes[:, col], VIEWS):
                draw_hand(ax, shown[0], axis, TRUTH_COLOR, "Ground truth")
                draw_hand(ax, shown[col], axis, PRED_COLOR, "Prediction")
                ax.set(xlim=(low[axis], high[axis]), ylim=(low[0], high[0]), aspect="equal", xticks=[], yticks=[])
                if col == 1:
                    ax.set_ylabel(title, fontsize=12)
            axes[0, col].set_title(f"{name}\n{errors[name][i]:.1f} mm")
        fig.suptitle(f"Test run {run}, frame {order} / {length}")
        fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(os.path.join(folder, f"run{run}_frame{order:04d}.png"), dpi=130)
        plt.close(fig)
    return folder


@torch.no_grad()
def save_depth_figures(net, dm, run_dir, frames_per_run):
    """고른 test 프레임마다 정답 Depth(왼쪽)와 예측 Depth(오른쪽)를 <run_dir>/depth/에 저장한다.

    한 장 안에서는 두 그림의 색 기준이 같다. 제목에는 그 프레임의 평균 오차가 나온다.

    입력
        net             LitDepth            cap을 받아 (pose, depth)를 돌려주는 모델
        dm              HandPoseDataModule  use_depth=True로 만든 것
        run_dir         str                 저장할 실행 폴더
        frames_per_run  int                 test run 하나당 그릴 프레임 수
    출력
        str             그림 폴더의 경로
    """
    dm.setup()
    cap, _, runs, depth = dm.datasets["test"].tensors
    folder = figure_dir(run_dir, "depth")
    for run, order, length, i in pick_frames(runs, frames_per_run):
        truth, pred = depth[i:i + 1], net(cap[i:i + 1])[1]
        all_pixels, valid_pixels = (e.item() for e in depth_errors_mm(pred, truth))
        images = [(t[0, 0] * DEPTH_NORM_SCALE).numpy() for t in (truth, pred)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
        for ax, image, title in zip(axes, images, ("Ground truth", "Prediction (v3)")):
            shown = ax.imshow(image, cmap="viridis", vmin=0, vmax=max(im.max() for im in images))
            ax.set(title=title, xticks=[], yticks=[])
        fig.colorbar(shown, ax=axes, label="Depth (mm), 0 = no value")
        fig.suptitle(f"Test run {run}, frame {order} / {length}   |   mean error: all pixels {all_pixels:.0f} mm, "
                     f"valid pixels {valid_pixels:.0f} mm")
        fig.savefig(os.path.join(folder, f"run{run}_frame{order:04d}.png"), dpi=130)
        plt.close(fig)
    return folder
