"""Train one Role D graph model on train, early-stop on validation, then write its val and
test_common prediction files (or, with --fold k, its held-out-county piece for RQ3).

    python Role-D/train.py --variant gcn-wind [gat ...] --horizon 6 --seed 0 [--fold k]

Several variants in one call share the loaded data and run one after another.

Settings are fixed in configs/frozen.json before any run, borrowed from the team's transformer
(width 64, AdamW 3e-4, batch 8 origins, hurdle loss with amount weight 0.1, patience 7) — the
same for every variant, nothing tuned on test. Each epoch draws a fresh random sixth of the
training origins (the transformer used a fixed sixth). Early stopping on validation
BCE + 0.1 × MSE of the mean amount, over the training counties. The 2022 test rows are predicted once, by the best epoch.

Checkpoints: last.pt after every epoch (about a minute) and best.pt, written to a temp file and
renamed, in Role-D/runs/<run>/ under the home directory; a restarted job resumes from
last.pt. SIGTERM (vacate, drain) stops at the next batch; the epoch is then redone on resume.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from src.data import load                          # noqa: E402
from src.heads import hurdle_loss                  # noqa: E402
from src.score import save_predictions, score, to_frame   # noqa: E402
from model import VARIANTS, GraphLSTM              # noqa: E402

STOP = False


def _stop(*_):
    global STOP
    STOP = True


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS + ("all",), nargs="+", required=True)
    p.add_argument("--horizon", type=int, choices=[1, 3, 6, 12, 24], default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--config", default=str(HERE / "configs" / "frozen.json"))
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--max-batches", type=int, default=0, help="smoke test: stop each epoch early")
    p.add_argument("--epochs", type=int, default=0, help="smoke test: override the epoch count")
    p.add_argument("--runs", default=str(HERE / "runs"))
    a = p.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    cfg = json.loads(Path(a.config).read_text())
    if a.epochs:
        cfg["epochs"] = a.epochs
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(int(os.environ.get("D_THREADS", os.cpu_count() or 1)))
    tr = load("train", a.horizon, fold=a.fold)
    va = load("val", a.horizon, fold=a.fold)
    for v in (VARIANTS if a.variant == ["all"] else a.variant):
        a1 = argparse.Namespace(**{**vars(a), "variant": v})
        train_one(a1, cfg, dev, tr, va)


def train_one(a, cfg, dev, tr, va):
    torch.manual_seed(a.seed)
    name = f"{a.variant}_H{a.horizon}_s{a.seed}" + ("" if a.fold is None else f"_f{a.fold}")
    run = Path(a.runs) / name
    run.mkdir(parents=True, exist_ok=True)
    if (run / "complete.json").exists():
        print(f"{name}: already complete", flush=True)
        return
    thr = float(tr["threshold_mm"])
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)  # noqa: E731
    static = T(tr["x_static"])
    adj_dist = T(tr["adjacency_distance"] + np.eye(159, dtype=np.float32))
    deg = adj_dist.sum(-1)
    adj_gcn = adj_dist / deg.sqrt()[:, None] / deg.sqrt()[None, :]        # D^-½ (A + I) D^-½
    mask_gat = torch.as_tensor((tr["distance_km"] <= cfg["gat_radius_km"]), device=dev)
    counties = (np.arange(159) if a.fold is None else np.asarray(tr["fold_counties"]["train"]))
    sel = torch.as_tensor(counties, device=dev)

    net = GraphLSTM(a.variant, thr, cfg["width"], cfg["layers"], cfg["heads"], cfg["dropout"]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n_par = sum(q.numel() for q in net.parameters())

    def forward(d, idx):
        adj = adj_gcn if a.variant == "gcn" else (T(d["wind_adjacency"](idx)) if a.variant == "gcn-wind" else None)
        return net(T(d["x_seq"][idx]), T(d["x_time"][idx]), static, adj, mask_gat)

    def predict(d):
        net.eval()
        P, M = [], []
        with torch.no_grad():
            for s in range(0, len(d["y_total"]), 16):
                out = forward(d, np.arange(s, min(s + 16, len(d["y_total"]))))
                P.append(out["p_occ"].cpu().numpy())
                M.append(out["mu_total"].cpu().numpy())
        return np.concatenate(P), np.concatenate(M)

    def val_loss():
        prob, mu = predict(va)
        y = va["y_total"][:, counties]
        pr, m = prob[:, counties], mu[:, counties]
        wet = y > thr
        bce = -np.mean(np.where(wet, np.log(np.clip(pr, 1e-7, 1)), np.log(np.clip(1 - pr, 1e-7, 1))))
        rmse = float(np.sqrt(((m - y) ** 2).mean(0)).mean())
        brier = float(((pr - wet) ** 2).mean(0).mean())
        # the training objective's occurrence part plus the county-mean RMSE scaled like it
        return float(bce + cfg["amount_weight"] * ((m - y) ** 2).mean()), rmse, brier

    epoch0, best, stale, log_time = 0, float("inf"), 0, 0.0
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=dev, weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        epoch0, best, stale, log_time = ck["epoch"] + 1, ck["best"], ck["stale"], ck["seconds"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        if dev == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        print(f"Resuming {name} at epoch {epoch0} (best {best:.5f}, stale {stale})", flush=True)
    (run / "hardware.json").write_text(json.dumps({
        "device": dev, "host": os.uname().nodename, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if dev == "cuda" else None,
        "threads": torch.get_num_threads(), "parameters": n_par, "config": cfg}, indent=2))

    n_tr = len(tr["y_total"])
    for epoch in range(epoch0, cfg["epochs"]):
        if stale >= cfg["patience"]:
            break
        t0 = time.time()
        net.train()
        rng = np.random.default_rng([a.seed, epoch])
        order = rng.choice(n_tr, min(cfg["origins_per_epoch"], n_tr), replace=False)
        tot, cnt = 0.0, 0
        for b, s in enumerate(range(0, len(order), cfg["batch_size"])):
            if STOP or (a.max_batches and b >= a.max_batches):
                break
            idx = np.sort(order[s: s + cfg["batch_size"]])
            out = forward(tr, idx)
            out = {k: v.index_select(1, sel) for k, v in out.items()}
            y = T(tr["y_total"][idx]).index_select(1, sel)
            loss = hurdle_loss(out, y, thr, cfg["amount_weight"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
            opt.step()
            tot += loss.item() * len(idx); cnt += len(idx)
        if STOP:
            print("SIGTERM: stopping; this epoch is redone on resume", flush=True)
            sys.exit(1)
        vl, vrmse, vbrier = val_loss()
        improved = vl < best
        best, stale = (vl, 0) if improved else (best, stale + 1)
        log_time += time.time() - t0
        ck = dict(model=net.state_dict(), optimizer=opt.state_dict(), epoch=epoch, best=best,
                  stale=stale, seconds=log_time, torch_rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state_all() if dev == "cuda" else None)
        if improved:
            atomic_save(ck, run / "best.pt")
        atomic_save(ck, run / "last.pt")
        rec = dict(epoch=epoch, train_loss=tot / max(cnt, 1), val_loss=vl, val_rmse=vrmse,
                   val_brier=vbrier, seconds=round(time.time() - t0, 1), improved=improved)
        with (run / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    net.load_state_dict(torch.load(run / "best.pt", map_location=dev, weights_only=False)["model"])
    t0 = time.time()
    if a.fold is None:
        for d in (va, load("test_common", a.horizon)):
            prob, mu = predict(d)
            path = save_predictions(d, p_occ=prob, mu_total=mu, family="gnn",
                                    variant=a.variant, seed=a.seed)
            print(path, score(path).summary.to_dict() if d["split"] == "val" else "", flush=True)
    else:
        d = load("test_common", a.horizon, fold=a.fold)
        prob, mu = predict(d)
        f = to_frame(d, prob, mu)
        f = f[f.county_id.isin(set(d["county_id"][d["fold_counties"]["test"]]))]
        f.to_parquet(run / "spatial-piece.parquet", index=False)
    (run / "complete.json").write_text(json.dumps({
        "best_val_loss": best, "train_seconds": round(log_time, 1),
        "predict_seconds": round(time.time() - t0, 1), "parameters": n_par}, indent=2))
    (run / "last.pt").unlink(missing_ok=True)     # keep only best.pt once finished
    print(f"{name}: done", flush=True)


if __name__ == "__main__":
    main()
