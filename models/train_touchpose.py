"""
Train / evaluate the TouchPose port (touchpose.py) on the DualPose dataset.

Training settings follow the TouchPose paper / repo:
    MSE for joints and depth, L = L_H + 0.25 * L_D (+ 0.2 * L_TC, unused: no touch labels),
    Adam lr 1e-3 with Keras-style decay 5e-6 (lr / (1 + decay * step)), batch 32, 200 epochs,
    capacitance scaled to [0, 1].

Usage (local or Colab, from the models/ folder):
    # same random frame split as the notebook's v1-v3 (seed 42, 20 %), comparable to report table 2
    python train_touchpose.py --split frame

    # leave-runs-out: validation runs are poses never seen in training (like TouchPose protocol 3)
    python train_touchpose.py --split run --folds 5
    python train_touchpose.py --split run --val-runs 4 11 21

    # train on run-averaged (denoised) joints instead of raw per-frame joints
    python train_touchpose.py --joints denoised

    # quick smoke test
    python train_touchpose.py --epochs 1 --limit 2000

Errors are always reported against BOTH label versions (raw per-frame and run-averaged),
so the result can be compared with v2 (denoised labels) and v3 (raw labels).
"""

import argparse
import json
import os
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from touchpose import TouchPoseNet  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MULTI = os.path.join(HERE, "..", "datasets", "paired_dataset_multitask.h5")
DEFAULT_DENOISED = os.path.join(HERE, "..", "datasets", "paired_dataset_denoised.h5")
UNIT_MM = 36.0878          # same conversion the notebook uses (assumes 87.5 mm palm length)
DEPTH_NORM_SCALE = 500.0   # same as notebook v3


def load_data(multi_path, denoised_path, limit=None):
    with h5py.File(multi_path, "r") as f:
        cap = f["capacitance"][:].astype(np.float32)
        joints_raw = f["joints"][:].astype(np.float32).reshape(len(cap), -1)
        depth = f["depth"][:].astype(np.float32)
        runs = f["run_ids"][:]
    with h5py.File(denoised_path, "r") as f:
        if not np.array_equal(f["run_ids"][:], runs):
            raise ValueError("run_ids of the two datasets differ; frames are not aligned")
        joints_den = f["joints"][:].astype(np.float32).reshape(len(cap), -1)
    if limit:
        idx = np.random.default_rng(0).choice(len(cap), size=min(limit, len(cap)), replace=False)
        idx.sort()
        cap, joints_raw, joints_den, depth, runs = cap[idx], joints_raw[idx], joints_den[idx], depth[idx], runs[idx]
    return cap, joints_raw, joints_den, depth, runs


def make_splits(args, runs):
    n = len(runs)
    if args.split == "frame":
        # identical to torch.utils.data.random_split(..., generator=manual_seed(42)) in the notebook
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(42)).numpy()
        n_val = int(n * args.val_ratio)
        train_idx, val_idx = perm[: n - n_val], perm[n - n_val:]
        return [("frame", np.sort(train_idx), np.sort(val_idx))]

    uniq = np.unique(runs)
    if args.val_runs:
        groups = [np.array(args.val_runs)]
    else:
        k = len(uniq) if args.folds <= 0 else args.folds
        shuffled = np.random.default_rng(args.seed).permutation(uniq)
        groups = [np.sort(shuffled[i::k]) for i in range(k)]
    if args.max_folds:
        groups = groups[: args.max_folds]
    splits = []
    for g in groups:
        missing = set(g.tolist()) - set(uniq.tolist())
        if missing:
            raise ValueError(f"unknown run ids: {sorted(missing)}")
        val_mask = np.isin(runs, g)
        splits.append((f"runs{'-'.join(map(str, g.tolist()))}", np.where(~val_mask)[0], np.where(val_mask)[0]))
    return splits


def mpjpe(pred, gt):
    """Mean per-joint Euclidean error, in dataset units. pred/gt: (B, 63)."""
    return torch.linalg.norm(pred.view(-1, 21, 3) - gt.view(-1, 21, 3), dim=2).mean(dim=1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    sums = {"mpjpe_raw": 0.0, "mpjpe_den": 0.0, "depth_mae_mm": 0.0, "loss_pose": 0.0, "loss_depth": 0.0}
    per_joint = torch.zeros(21)
    n = 0
    for cap, j_target, j_raw, j_den, depth in loader:
        cap, j_target, j_raw, j_den, depth = (t.to(device) for t in (cap, j_target, j_raw, j_den, depth))
        pose, _, pred_depth = model(cap)
        b = cap.size(0)
        sums["loss_pose"] += nn.functional.mse_loss(pose, j_target).item() * b
        sums["loss_depth"] += nn.functional.mse_loss(pred_depth, depth).item() * b
        sums["mpjpe_raw"] += mpjpe(pose, j_raw).sum().item()
        sums["mpjpe_den"] += mpjpe(pose, j_den).sum().item()
        sums["depth_mae_mm"] += ((pred_depth - depth).abs().mean(dim=(1, 2, 3)) * DEPTH_NORM_SCALE).sum().item()
        per_joint += torch.linalg.norm(pose.view(-1, 21, 3) - j_den.view(-1, 21, 3), dim=2).sum(0).cpu()
        n += b
    out = {k: v / n for k, v in sums.items()}
    out["per_joint_den_mm"] = (per_joint / n * UNIT_MM).round(decimals=2).tolist()
    return out


def run_fold(name, train_idx, val_idx, data, args, device, out_dir):
    cap, joints_raw, joints_den, depth, _ = data
    target = joints_den if args.joints == "denoised" else joints_raw

    cap_scale = float(cap[train_idx].max())  # [0, 1] scaling, fitted on the training part only
    def tensors(idx):
        return TensorDataset(
            torch.from_numpy(np.clip(cap[idx] / cap_scale, 0.0, None)),
            torch.from_numpy(target[idx]),
            torch.from_numpy(joints_raw[idx]),
            torch.from_numpy(joints_den[idx]),
            torch.from_numpy(depth[idx] / DEPTH_NORM_SCALE),
        )
    train_loader = DataLoader(tensors(train_idx), batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(tensors(val_idx), batch_size=256, shuffle=False)

    model = TouchPoseNet(in_channels=cap.shape[1], input_size=cap.shape[2:], depth_size=depth.shape[2:]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Keras legacy Adam 'decay': lr_t = lr / (1 + decay * iterations)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (1.0 + args.decay * step))

    print(f"\n=== fold {name}: train {len(train_idx)} frames, val {len(val_idx)} frames, "
          f"target joints = {args.joints}, cap scale = {cap_scale:.1f}")
    best, best_epoch, history = None, -1, []
    ckpt = os.path.join(out_dir, f"touchpose_{name}_{args.joints}.pth")
    for epoch in range(args.epochs):
        model.train()
        t0, tot, cnt = time.time(), 0.0, 0
        for cap_b, j_target, _, _, depth_b in train_loader:
            cap_b, j_target, depth_b = cap_b.to(device), j_target.to(device), depth_b.to(device)
            pose, _, pred_depth = model(cap_b)
            loss = nn.functional.mse_loss(pose, j_target) + args.alpha * nn.functional.mse_loss(pred_depth, depth_b)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            tot += loss.item() * cap_b.size(0)
            cnt += cap_b.size(0)

        ev = evaluate(model, val_loader, device)
        ev["epoch"], ev["train_loss"] = epoch + 1, tot / max(cnt, 1)
        history.append({k: v for k, v in ev.items() if k != "per_joint_den_mm"})
        # model selection on the training target's validation error, as the notebook does with val loss
        score = ev["mpjpe_den"] if args.joints == "denoised" else ev["mpjpe_raw"]
        if best is None or score < (best["mpjpe_den"] if args.joints == "denoised" else best["mpjpe_raw"]):
            best, best_epoch = ev, epoch + 1
            torch.save(model.state_dict(), ckpt)
        if epoch == 0 or (epoch + 1) % args.print_every == 0 or epoch + 1 == args.epochs:
            print(f"epoch {epoch + 1:3d}/{args.epochs} | lr {optimizer.param_groups[0]['lr']:.2e} | "
                  f"train {ev['train_loss']:.5f} | val MPJPE raw {ev['mpjpe_raw'] * UNIT_MM:6.2f} mm, "
                  f"denoised {ev['mpjpe_den'] * UNIT_MM:6.2f} mm | depth {ev['depth_mae_mm']:6.2f} mm "
                  f"| {time.time() - t0:.1f}s")

    print(f"best epoch {best_epoch}: MPJPE vs raw {best['mpjpe_raw']:.4f} units ({best['mpjpe_raw'] * UNIT_MM:.2f} mm), "
          f"vs denoised {best['mpjpe_den']:.4f} units ({best['mpjpe_den'] * UNIT_MM:.2f} mm), "
          f"depth MAE {best['depth_mae_mm']:.2f} mm  -> {ckpt}")
    return {"fold": name, "best_epoch": best_epoch, "n_train": len(train_idx), "n_val": len(val_idx),
            "best": best, "history": history}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=DEFAULT_MULTI, help="paired_dataset_multitask.h5")
    p.add_argument("--denoised", default=DEFAULT_DENOISED, help="paired_dataset_denoised.h5 (run-averaged joints)")
    p.add_argument("--joints", choices=["raw", "denoised"], default="raw", help="training target joints")
    p.add_argument("--split", choices=["frame", "run"], default="frame")
    p.add_argument("--val-ratio", type=float, default=0.20, help="for --split frame")
    p.add_argument("--folds", type=int, default=5, help="for --split run; 0 = leave-one-run-out")
    p.add_argument("--max-folds", type=int, default=0, help="run only the first N folds (0 = all)")
    p.add_argument("--val-runs", type=int, nargs="+", help="explicit validation run ids (one fold)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--decay", type=float, default=5e-6)
    p.add_argument("--alpha", type=float, default=0.25, help="depth loss weight")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="use a random subset of N frames (smoke test)")
    p.add_argument("--print-every", type=int, default=5)
    p.add_argument("--out", default=HERE, help="where checkpoints and the results json go")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    data = load_data(args.data, args.denoised, args.limit or None)
    print(f"frames {len(data[0])}, runs {len(np.unique(data[4]))}, device {device}")

    results = [run_fold(name, tr, va, data, args, device, args.out) for name, tr, va in make_splits(args, data[4])]

    if len(results) > 1:
        raw = np.array([r["best"]["mpjpe_raw"] for r in results]) * UNIT_MM
        den = np.array([r["best"]["mpjpe_den"] for r in results]) * UNIT_MM
        dep = np.array([r["best"]["depth_mae_mm"] for r in results])
        print(f"\n=== {len(results)} folds: MPJPE vs raw {raw.mean():.2f} ± {raw.std():.2f} mm, "
              f"vs denoised {den.mean():.2f} ± {den.std():.2f} mm, depth {dep.mean():.2f} ± {dep.std():.2f} mm")

    out_json = os.path.join(args.out, f"touchpose_results_{args.split}_{args.joints}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "unit_mm": UNIT_MM, "folds": results}, f, indent=1)
    print(f"results -> {out_json}")


if __name__ == "__main__":
    main()
