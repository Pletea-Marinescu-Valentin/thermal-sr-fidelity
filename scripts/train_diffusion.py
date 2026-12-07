"""Train the conditional residual diffusion super-resolver (reviewer request R2.8).

Same data pipeline, patches and normalization as the other methods. Selection
follows the rule used for every generative arm: the exponential moving average
of the weights at the end of the training budget, with no validation-based
checkpoint choice.

Run: .venv/Scripts/python.exe scripts/train_diffusion.py --dataset adas|flame3
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsrf.models.common import interpolated_base  # noqa: E402
from tsrf.models.diffusion import ResidualDiffusionSR  # noqa: E402
from tsrf.train.trainer import set_seed  # noqa: E402


def datasets(name, patch, scale):
    if name == "flame3":
        from tsrf.data.flame3 import Flame3PatchDataset, Flame3Scaler
        return Flame3PatchDataset("f3train", scaler=Flame3Scaler(), patch_lr=patch,
                                  scale=scale, preset="classic", augment=True)
    from tsrf.data.dataset import ThermalPatchDataset, load_scaler
    return ThermalPatchDataset("train", scaler=load_scaler(), patch_lr=patch,
                               scale=scale, preset="classic", augment=True)


@torch.no_grad()
def residual_scale(loader, scale, device, n=100):
    vals = []
    for i, (lr, hr) in enumerate(loader):
        lr, hr = lr.to(device), hr.to(device)
        vals.append((hr - interpolated_base(lr, scale)).std().item())
        if i + 1 >= n:
            break
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adas", choices=("adas", "flame3"))
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=32, help="LR patch size")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    suffix = "_flame3" if args.dataset == "flame3" else ""
    out = Path(args.out or f"runs/diffusion_x{args.scale}_classic{suffix}")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    set_seed(args.seed)

    ds = datasets(args.dataset, args.patch, args.scale)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                        num_workers=0, pin_memory=True)

    ck_path = out / "last.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        res_scale = ck["res_scale"]
    else:
        ck, res_scale = None, residual_scale(loader, args.scale, device)
    model = ResidualDiffusionSR(scale=args.scale, res_scale=res_scale).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-6)
    step, history = 0, []
    if ck is not None:
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, history = ck["step"], ck.get("history", [])
        print(f"resumed from {ck_path} at step {step}", flush=True)
    print(f"diffusion SR {model.n_params / 1e6:.2f}M params, dataset {args.dataset}, "
          f"residual scale {res_scale:.5f}", flush=True)

    def save():
        state = {"step": step, "model": model.state_dict(), "ema": ema.state_dict(),
                 "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "res_scale": res_scale, "history": history,
                 "args": vars(args)}
        tmp = out / "last.pt.tmp"
        torch.save(state, tmp)
        tmp.replace(ck_path)

    t0, run = time.time(), []
    it = iter(loader)
    model.train()
    while step < args.steps:
        try:
            lr, hr = next(it)
        except StopIteration:
            it = iter(loader)
            lr, hr = next(it)
        lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.loss(lr, hr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(args.ema).add_(pm.detach(), alpha=1 - args.ema)
        step += 1
        run.append(loss.item())
        if step % 200 == 0:
            print(f"  step {step:6d}/{args.steps}  loss {np.mean(run[-200:]):.4f}  "
                  f"{200 / max(time.time() - t0, 1e-9):.1f} it/s", flush=True)
            t0 = time.time()
        if step % 5000 == 0:
            history.append({"step": step, "loss": float(np.mean(run[-5000:]))})
            (out / "history.json").write_text(json.dumps(history, indent=1))
        if step % 1000 == 0:   # ~7 min of training: an interruption costs little
            save()
    save()
    print("diffusion done", flush=True)


if __name__ == "__main__":
    main()
