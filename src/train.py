"""Train candidate forecasters and store full val/test predictions for orchestration.

Usage: DATASET=ETTh1 python src/train.py --stage pool|baseline [--horizons 96 192 336 720]
Runs are resumable: a config whose test predictions already exist is skipped.
"""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from data import DATASET, load_scaled, pred_dir, Windows
from models import REGISTRY

ROOT = os.path.join(os.path.dirname(__file__), "..")
PRED_DIR = pred_dir()
_LOG_DIR = os.path.join(ROOT, "results") if DATASET == "ETTh1" else os.path.join(ROOT, "results", DATASET)
RUN_LOG = os.path.join(_LOG_DIR, f"runs{os.environ.get('RUN_TAG', '')}.jsonl")  # one log per process

# Pool members share one recipe per family across datasets; PatchTST follows its official per-dataset script.
RECIPES = {
    "linear": dict(lr=5e-3, bs=32, epochs=10, patience=3, lradj="type1"),
    "RMLP": dict(lr=1e-3, bs=32, epochs=10, patience=3, lradj="type1"),
    "iTransformer": dict(lr=1e-4, bs=32, epochs=10, patience=3, lradj="type1"),
}
PATCHTST_SMALL = dict(e_layers=3, n_heads=4, d_model=16, d_ff=128, dropout=0.3)
PATCHTST_LARGE = dict(e_layers=3, n_heads=16, d_model=128, d_ff=256, dropout=0.2)
PATCHTST = {  # (architecture, recipe) from PatchTST_supervised/scripts/PatchTST/*.sh
    "ETTh1": (PATCHTST_SMALL, dict(lr=1e-4, bs=128, epochs=100, patience=100, lradj="type3")),
    "ETTh2": (PATCHTST_SMALL, dict(lr=1e-4, bs=128, epochs=100, patience=100, lradj="type3")),
    "ETTm1": (PATCHTST_LARGE, dict(lr=1e-4, bs=128, epochs=100, patience=20, lradj="TST", pct_start=0.4)),
    "Weather": (PATCHTST_LARGE, dict(lr=1e-4, bs=128, epochs=100, patience=20, lradj="type3")),
}
AMP = os.environ.get("AMP", "0") == "1"  # bf16 autocast, used only for the large PatchTST configuration


def recipe(model):
    if model == "PatchTST":
        return PATCHTST[DATASET][1]
    return RECIPES.get(model, RECIPES["linear"])


def model_kwargs(model):
    return PATCHTST[DATASET][0] if model == "PatchTST" else {}


def lr_at(r, epoch):  # epoch is 1-based, as in the reference code
    if r["lradj"] == "type1":
        return r["lr"] * 0.5 ** (epoch - 1)
    return r["lr"] if epoch < 3 else r["lr"] * 0.9 ** (epoch - 3)


def pool_configs():
    cfgs = []
    for L in (96, 192, 336, 512, 720):
        for m in ("Linear", "NLinear", "DLinear", "RLinear"):
            cfgs.append(dict(model=m, L=L))
    cfgs += [dict(model="RMLP", L=L) for L in (336, 720)]
    cfgs += [dict(model="iTransformer", L=L) for L in (96, 336)]
    # PatchTST/64 is added on ETTh1 only, where it is the reported state of the art
    cfgs += [dict(model="PatchTST", L=L) for L in ((336, 512) if DATASET == "ETTh1" else (336,))]
    return cfgs


def tag(c, seed):
    return f"{c['model']}_L{c['L']}_s{seed}"


@torch.no_grad()
def predict(net, ds, bs=512):
    net.eval()
    out = []
    for i in range(0, len(ds), bs):
        x, _ = ds.batch(torch.arange(i, min(i + bs, len(ds)), device=ds.s.device))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            out.append(net(x).float())
    return torch.cat(out)


def run(c, H, seed, series, bnd, dev):
    out_dir = os.path.join(PRED_DIR, f"H{H}")
    os.makedirs(out_dir, exist_ok=True)
    name = tag(c, seed)
    if os.path.exists(os.path.join(out_dir, name + "_test.npy")):
        return None
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    r = recipe(c["model"])
    tr, va, te = (Windows(series, bnd, s, c["L"], H, dev) for s in ("train", "val", "test"))
    net = REGISTRY[c["model"]](c["L"], H, series.shape[1], **model_kwargs(c["model"])).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=r["lr"])
    nb = len(tr) // r["bs"]  # training drops the last partial batch, as in the reference code
    sched = (torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=r["lr"], steps_per_epoch=nb, epochs=r["epochs"],
                                                 pct_start=r["pct_start"]) if r["lradj"] == "TST" else None)
    yv = va.targets()
    best, best_state, wait, t0, ep_done = float("inf"), None, 0, time.time(), 0
    for ep in range(1, r["epochs"] + 1):
        net.train()
        perm = torch.randperm(len(tr), device=dev)
        for b in range(nb):
            x, y = tr.batch(perm[b * r["bs"] : (b + 1) * r["bs"]])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                loss = F.mse_loss(net(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched:
                sched.step()
        ep_done = ep
        v = F.mse_loss(predict(net, va), yv).item()
        if v < best:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= r["patience"]:
                break
        if not sched:
            for g in opt.param_groups:
                g["lr"] = lr_at(r, ep + 1)
    net.load_state_dict(best_state)
    pv, pt = predict(net, va), predict(net, te)
    yt = te.targets()
    np.save(os.path.join(out_dir, name + "_val.npy"), pv.cpu().numpy())
    np.save(os.path.join(out_dir, name + "_test.npy"), pt.cpu().numpy())
    rec = dict(name=name, data=DATASET, H=H, seed=seed, **c, val_mse=best,
               test_mse=F.mse_loss(pt, yt).item(), test_mae=F.l1_loss(pt, yt).item(),
               epochs=ep_done, secs=round(time.time() - t0, 1), amp=AMP,
               params=sum(p.numel() for p in net.parameters()))
    os.makedirs(os.path.dirname(RUN_LOG), exist_ok=True)
    with open(RUN_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def save_targets(series, bnd, dev, horizons):
    for H in horizons:
        d = os.path.join(PRED_DIR, f"H{H}")
        os.makedirs(d, exist_ok=True)
        for s in ("val", "test"):
            p = os.path.join(d, f"y_{s}.npy")
            if not os.path.exists(p):
                np.save(p, Windows(series, bnd, s, 96, H, dev).targets().cpu().numpy())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pool", "baseline"], default="pool")
    ap.add_argument("--horizons", type=int, nargs="+", default=[96, 192, 336, 720])
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--max-epochs", type=int, default=None, help="timing runs only")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    series, bnd = load_scaled()
    save_targets(series, bnd, dev, a.horizons)
    if a.stage == "pool":
        jobs = [(c, s) for c in pool_configs() for s in (0, 1, 2)]
    else:  # extra seeds of the official PatchTST/42 configuration for the baseline's seed spread
        jobs = [(dict(model="PatchTST", L=336), s) for s in (3, 4)]
    if a.models:
        jobs = [j for j in jobs if j[0]["model"] in a.models]
    for H in a.horizons:
        for c, s in jobs:
            rec = run(c, H, s, series, bnd, dev)
            if rec:
                print(json.dumps(rec), flush=True)
