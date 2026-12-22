"""
networks.py의 모델들을 같은 설정, 같은 run 단위 분할로 학습하고 관절 예측을 비교한다.

    python compare_models.py                          # 전체 모델, 100 epoch, 프레임별(raw) 관절 라벨
    python compare_models.py --models v1 v1_lstm      # 일부만
    python compare_models.py --models v1 v2_coordconv v2_resblock v2   # CoordConv와 ResBlock의 효과 따로 보기
    python compare_models.py --epochs 1               # 동작 확인용
    python compare_models.py --joints denoised        # 프레임별 대신 run 평균 관절 라벨
    python compare_models.py --figures-only runs/<폴더> --frames-per-run 10   # 학습 없이 표와 그림만 다시

실행할 때마다 runs/<날짜_시각>_<라벨>/ 폴더가 새로 생긴다.
    v1/, v1_lstm/, v2/, ...          모델별 체크포인트와 metrics.csv
    comparison.csv, comparison.png   비교표와 학습 곡선
    summary.csv, summary.png         모델별 MPJPE와 평균 각도 오차
    angles.csv                       손가락 각도 오차 (모델별 요약)
    angles_by_joint.csv              손가락 각도 오차 (관절별)
    fingers.csv, fingers.png         손가락별 MPJPE와 각도 오차
    joints/*.png                     test run마다 몇 프레임씩, 입력 이미지와 정답·예측 관절

Depth를 예측하는 v3는 depth_v3.py에서 따로 학습한다.
"""

import argparse
import os

import pandas as pd

from datamodule import HandPoseDataModule
from lit_model import LitHandPose
from networks import MODEL_NAMES
from utils import (EPOCHS, ETA_MIN, FINGERS, FRAMES_PER_RUN, LEARNING_RATE, RUNS_DIR, collect_results, fit_and_test, new_run_dir,
                   plot_finger_errors, plot_learning_curves, plot_summary, predict_test, save_angle_tables, save_finger_table,
                   save_joint_figures)


def report(table, dm, run_dir, frames_per_run):
    """학습이 끝난 실행 폴더에 모델별 요약, 학습 곡선, 각도 표, 손가락별 결과, 관절 그림을 저장하고 요약을 출력한다.

    입력
        table           DataFrame           비교표 (모델마다 한 행)
        dm              HandPoseDataModule  학습 때와 같은 설정이어야 한다
        run_dir         str                 실행 폴더
        frames_per_run  int                 test run 하나당 그림으로 저장할 프레임 수
    출력
        Figure          학습 곡선 그림
    """
    fig = plot_learning_curves(table["model"], run_dir)
    preds = predict_test(LitHandPose, table, dm, run_dir)
    angles = save_angle_tables(preds, dm, run_dir)
    summary = table.merge(angles[["model", "joint_angle_deg", "pitch_deg", "yaw_deg"]], on="model")
    summary.to_csv(os.path.join(run_dir, "summary.csv"), index=False)
    plot_summary(summary, run_dir)
    fingers = save_finger_table(preds, dm, run_dir)
    plot_finger_errors(fingers, run_dir)
    save_joint_figures(preds, dm, run_dir, frames_per_run)
    print("\n손가락 각도 오차 (도)")
    print(angles.round(1).to_string(index=False))
    print("\n손가락별 MPJPE (mm)")
    print(fingers.pivot(index="model", columns="finger", values="mpjpe_mm")
          .loc[list(preds), list(FINGERS)].round(1).to_string(), "\n")
    return fig


def compare(models=MODEL_NAMES, epochs=EPOCHS, joints="raw", progress=True, frames_per_run=FRAMES_PER_RUN,
            root=RUNS_DIR):
    """모델들을 차례로 학습하고 비교 결과를 새 실행 폴더에 저장한다.

    입력
        models          list[str]  학습할 모델 이름 (networks.MODEL_NAMES 중에서)
        epochs          int        학습 epoch 수
        joints          str        관절 라벨. "raw"(프레임별) 또는 "denoised"(run 평균)
        progress        bool       진행 막대를 보일지
        frames_per_run  int        test run 하나당 그림으로 저장할 프레임 수
        root            str        실행 폴더를 만들 위치
    출력
        table           DataFrame  비교표 (comparison.csv와 같음)
        fig             Figure     학습 곡선 그림
    """
    run_dir = new_run_dir(joints, root)
    print("저장 폴더:", run_dir)
    dm = HandPoseDataModule(joints=joints)
    dm.describe()
    table = pd.DataFrame([
        fit_and_test(lambda: LitHandPose(name, lr=LEARNING_RATE, eta_min=ETA_MIN, window=dm.window),
                     dm, run_dir, name, "val_mpjpe_mm", epochs, progress)
        for name in models
    ])
    table.to_csv(os.path.join(run_dir, "comparison.csv"), index=False)
    return table, report(table, dm, run_dir, frames_per_run)


def figures_only(run_dir, joints="raw", frames_per_run=FRAMES_PER_RUN):
    """실행 폴더에 지금 들어 있는 모든 모델로 표와 그림만 다시 만든다. 다른 실행에서 옮겨 온 모델 폴더도 포함된다.

    학습 직후의 비교표 comparison.csv는 고치지 않는다. 현재 모델들의 비교표는 summary.csv다.

    입력
        run_dir         str  실행 폴더
        joints          str  학습 때 쓴 관절 라벨. 다르면 predict_test가 오류를 내고 멈춘다
        frames_per_run  int  test run 하나당 그림으로 저장할 프레임 수
    출력
        없음
    """
    table = collect_results(run_dir)
    dm = HandPoseDataModule(joints=joints, window=int(table["window"].max()))
    report(table, dm, run_dir, frames_per_run)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--joints", choices=["raw", "denoised"], default="raw")
    p.add_argument("--out", default=RUNS_DIR, help="실행 폴더를 만들 위치")
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--frames-per-run", type=int, default=FRAMES_PER_RUN, help="test run 하나당 그림으로 저장할 프레임 수")
    p.add_argument("--figures-only", metavar="FOLDER", help="학습하지 않고 이 실행 폴더의 표와 그림만 다시 만든다")
    a = p.parse_args()
    if a.frames_per_run < 1:
        p.error("--frames-per-run은 1 이상이어야 합니다")
    if a.figures_only:
        figures_only(a.figures_only, a.joints, a.frames_per_run)
        print("저장 폴더:", a.figures_only)
    else:
        result, _ = compare(a.models, a.epochs, a.joints, not a.no_progress, a.frames_per_run, a.out)
        print(result.round(2).to_string(index=False))
