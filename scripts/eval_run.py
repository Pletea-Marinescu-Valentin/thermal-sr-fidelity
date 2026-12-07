"""Run the full protocol on one method, for the arms added in the revision.

Covers what the original evaluation scripts do not: the factorial objective arms
(RRDB generators fine-tuned with L1 only, L1 + perceptual, L1 + adversarial),
the residual diffusion model, and the FLAME 3 within-camera split (XT709
plot 1, used as an evaluation set by every end-of-budget arm). Output follows
the existing per-frame and aggregate format, so the table and comparison
scripts read it unchanged.

Examples
  eval_run.py --dataset adas   --method rrdb_l1cont
  eval_run.py --dataset flame3 --method diffusion
  eval_run.py --dataset flame3 --split f3val --method esrgan
  eval_run.py --dataset adas   --method bicubic --extra    # perceptual extras only
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsrf.data.degradation import imresize_bicubic  # noqa: E402
from tsrf.eval import aggregate, load_checkpoint, torch_upsampler  # noqa: E402
from tsrf.eval.runner import (  # noqa: E402
    evaluate_split, evaluate_split_flame3, load_scaler,
)
from tsrf.models import build_model  # noqa: E402
from tsrf.models.registry import MODEL_SPECS  # noqa: E402

RESULTS = Path("results")

#: Where each method's weights live, per dataset. Every arm here is evaluated at
#: the end of its training budget (last.pt), the selection rule shared by all
#: generative and factorial arms.
RUNS = {
    "edsr_lite": ("runs/edsr_lite_x{x}_classic{s}", "best.pt", "edsr_lite"),
    "rrdb": ("runs/rrdb_x{x}_classic{s}", "best.pt", "rrdb"),
    "swinir_lite": ("runs/swinir_lite_x{x}_classic{s}", "best.pt", "swinir_lite"),
    "esrgan": ("runs/esrgan_x{x}_classic{s}", "last.pt", "rrdb"),
    "rrdb_l1cont": ("runs/rrdb_l1cont_x{x}_classic{s}", "last.pt", "rrdb"),
    "rrdb_l1perc": ("runs/rrdb_l1perc_x{x}_classic{s}", "last.pt", "rrdb"),
    "rrdb_l1gan": ("runs/rrdb_l1gan_x{x}_classic{s}", "last.pt", "rrdb"),
    "diffusion": ("runs/diffusion_x{x}_classic{s}", "last.pt", "diffusion"),
}


def scaler_for(dataset):
    if dataset == "flame3":
        from tsrf.data.flame3 import Flame3Scaler
        return Flame3Scaler()
    return load_scaler()


def diffusion_upsampler(path, scaler, steps=50, seed=1337):
    from tsrf.models.diffusion import ResidualDiffusionSR
    ck = torch.load(path, map_location="cuda", weights_only=False)
    model = ResidualDiffusionSR(res_scale=ck["res_scale"]).cuda().eval()
    model.load_state_dict(ck["ema"])
    print(f"  diffusion: {path} (step {ck['step']})", flush=True)
    counter = {"i": 0}

    @torch.no_grad()
    def run(lr_native):
        # one seeded noise draw per call, in call order, so reruns reproduce
        g = torch.Generator("cuda").manual_seed(seed + counter["i"])
        counter["i"] += 1
        x = torch.from_numpy(scaler.normalize(np.asarray(lr_native, np.float32)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model.sample(x[None, None].cuda(), steps=steps, generator=g)
        y = y.float().clamp(0, 1)[0, 0].cpu().numpy()
        return scaler.denormalize(y)

    return run


def method_callable(name, dataset, scaler, scale=4):
    if name == "bicubic":
        return lambda lr: imresize_bicubic(lr, scale)
    run, ck, arch = RUNS[name]
    path = Path(run.format(x=scale, s="_flame3" if dataset == "flame3" else "")) / ck
    if arch == "diffusion":
        return diffusion_upsampler(path, scaler)
    spec = MODEL_SPECS[arch]
    net = build_model(spec["builder"], scale=scale, **spec["kwargs"])
    net, step, _ = load_checkpoint(net, path)
    print(f"  {name}: {path} (step {step})", flush=True)
    return torch_upsampler(net, scaler)


def perceptual_extras(dataset, method, model, scaler, limit=None):
    """LPIPS (AlexNet and VGG) and DISTS, on the global normalization used by the
    protocol and on a per-frame contrast stretch (reference p1-p99 mapped to
    [0, 1], the way an operator views a thermogram), for reviewer request R1.6."""
    import lpips
    import piq
    from PIL import Image

    from tsrf.data.degradation import degrade
    dev = "cuda"
    nets = {"lpips_alex": lpips.LPIPS(net="alex", verbose=False).to(dev).eval(),
            "lpips_vgg": lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()}
    dists = piq.DISTS(reduction="none").to(dev)

    if dataset == "flame3":
        from tsrf.data.flame3 import frames as f3_frames, load_celsius
        paths = f3_frames("cv")[:limit] if limit else f3_frames("cv")
        items = [(p.as_posix(), (lambda p=p: load_celsius(p)), 1.0) for p in paths]
    else:
        from tsrf.eval.runner import load_splits
        d = Path("data/adas/images_thermal_val/analyticsData")
        names = load_splits()["test"]
        names = names[:limit] if limit else names
        items = [(n, (lambda n=n: np.array(Image.open(d / n), dtype=np.float64)), 0.04)
                 for n in names]

    def t3(x):
        return torch.from_numpy(np.clip(x, 0, 1).astype(np.float32))[None, None].repeat(
            1, 3, 1, 1).to(dev)

    recs = []
    for i, (name, load, kpc) in enumerate(items, 1):
        hr = load()
        lr = degrade(hr, scale=4, preset="classic", k_per_count=kpc)
        sr = np.asarray(model(lr), dtype=np.float64)
        g, p = scaler.normalize(hr), scaler.normalize(sr)
        lo, hi = np.percentile(hr, [1, 99])
        gs, ps = (hr - lo) / max(hi - lo, 1e-9), (sr - lo) / max(hi - lo, 1e-9)
        rec = {"name": name}
        with torch.no_grad():
            for tag, (a, b) in {"global": (p, g), "stretch": (ps, gs)}.items():
                A, B = t3(a), t3(b)
                for k, net in nets.items():
                    rec[f"{k}_{tag}"] = float(net(A * 2 - 1, B * 2 - 1).item())
                rec[f"dists_{tag}"] = float(dists(A, B).item())
        recs.append(rec)
        if i % 200 == 0:
            print(f"    extras {i}/{len(items)}", flush=True)
    prefix = "f3_" if dataset == "flame3" else ""
    (RESULTS / f"extra_{prefix}{method}.json").write_text(json.dumps(recs))
    print(f"wrote results/extra_{prefix}{method}.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adas", choices=("adas", "flame3"))
    ap.add_argument("--split", default=None, help="default: test (f3test on FLAME 3)")
    ap.add_argument("--method", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--extra", action="store_true",
                    help="only the additional perceptual metrics (R1.6)")
    args = ap.parse_args()

    scaler = scaler_for(args.dataset)
    model = method_callable(args.method, args.dataset, scaler, args.scale)
    if args.extra:
        perceptual_extras(args.dataset, args.method, model, scaler, args.limit)
        return
    t0 = time.time()
    if args.dataset == "flame3":
        split = args.split or "f3test"
        records, names, clusters = evaluate_split_flame3(
            model, split, limit=args.limit, scaler=scaler, progress_every=100)
        if split == "f3val":
            # plot 1 is continuous video: temporal blocks of 10 frames (well above
            # the measured integrated autocorrelation) are the sampling unit
            clusters = [f"block{i // 10}" for i in range(len(names))]
        prefix = {"f3test": "f3_", "f3val": "f3wc_"}[split]
    else:
        records, names, clusters = evaluate_split(
            model, split=args.split or "test", limit=args.limit, scaler=scaler,
            scale=args.scale)
        prefix = "" if args.scale == 4 else f"x{args.scale}_"
    print(f"  {len(records)} frames in {time.time() - t0:.0f}s", flush=True)

    tag = f"{prefix}{args.method}_classic"
    agg = aggregate(records, clusters)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{tag}_per_frame.json").write_text(json.dumps(
        {"names": names, "clusters": clusters, "videos": clusters,
         "records": records}))
    (RESULTS / f"{tag}.json").write_text(json.dumps(
        {"model": args.method, "dataset": args.dataset, "split": args.split,
         "n_frames": len(records), "n_clusters": len(set(clusters)),
         "aggregate": agg}, indent=1))
    print(f"wrote results/{tag}.json", flush=True)


if __name__ == "__main__":
    main()
