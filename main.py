"""Training, evaluation and controlled timing for MPC-HGCL."""

import argparse
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from models import MPCHGCL
from utils.evaluate import classify, cluster, format_summary, summarize
from utils.load_data import GRAPH_VARIANTS, INPUTS, load_data, propagation

ROOT = Path(__file__).resolve().parent
VARIANTS = (
    "full",
    "two_view",
    "no_transformer",
    "weighted_hop_sum",
    "no_hop_attention",
    "no_hop_position",
    "no_hop_residual",
    "zero_hop_bias",
    "no_ns_loss",
    "no_mh_loss",
    "all_pairs",
    "joint_pool",
    *GRAPH_VARIANTS,
)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=INPUTS, default="acm")
    p.add_argument("--variant", choices=VARIANTS, default="full")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = p.add_mutually_exclusive_group()
    seeds.add_argument(
        "--seed",
        dest="seeds",
        type=int,
        nargs=1,
        metavar="N",
        help="Override the dataset's default training seed",
    )
    seeds.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        metavar="N",
        help="Explicitly train once per listed seed",
    )
    p.add_argument("--graph-seed", type=int, default=0)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--output", type=Path, help="New directory for this experiment")
    p.add_argument("--gamma", type=float)
    p.add_argument("--lam", type=float)
    p.add_argument("--tau", type=float)
    p.add_argument("--hops", dest="t_hops", type=int)
    p.add_argument("--epochs", dest="nb_epochs", type=int)
    p.add_argument("--probe-epochs", type=int, default=200)
    p.add_argument("--probe-repeats", type=int, default=50)
    p.add_argument("--cluster-repeats", type=int, default=10)
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="Time 20 updates after 5 warm-up updates",
    )
    a = p.parse_args()
    if a.seeds is None:
        a.seeds = [dataset_settings(a.dataset)["seed"]]
    if (
        len(set(a.seeds)) != len(a.seeds)
        or not all(isinstance(seed, int) and 0 <= seed < 2**32 for seed in a.seeds)
        or a.graph_seed < 0
    ):
        p.error(
            "Use distinct 32-bit unsigned training seeds and a nonnegative graph seed"
        )
    if min(a.probe_epochs, a.probe_repeats, a.cluster_repeats) < 1:
        p.error("Evaluation counts must be positive")
    return a


def dataset_settings(dataset):
    return json.loads((ROOT / "configs" / (dataset + ".json")).read_text())


def config(a):
    values = dataset_settings(a.dataset)
    values.pop("seed")  # The resolved training seeds are saved under options.seeds.
    for name in ("gamma", "lam", "tau", "t_hops", "nb_epochs"):
        if getattr(a, name, None) is not None:
            values[name] = getattr(a, name)
    cfg = SimpleNamespace(**values)
    if not (
        0 <= cfg.lam <= 1
        and cfg.tau > 0
        and cfg.gamma >= 0
        and cfg.nb_epochs > 0
        and cfg.t_hops >= 0
    ):
        raise ValueError(
            "Invalid weights, temperature, epoch limit or maximum hop count"
        )
    return cfg


def prepare(a, cfg, seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
        torch.cuda.manual_seed_all(seed)
    neighbors, feats, mps, pos, label, splits = load_data(a.data, cfg)
    t = time.perf_counter()
    graphs, meta = propagation(a.data, cfg, a.variant, a.graph_seed)
    prep = time.perf_counter() - t
    model = MPCHGCL(
        cfg.hidden_dim,
        [x.shape[1] for x in feats],
        cfg.feat_drop,
        cfg.attn_drop,
        len(mps),
        cfg.sample_rate,
        cfg.nei_num,
        cfg.tau,
        cfg.lam,
        cfg.t_hops,
        cfg.t_pe_dim,
        cfg.t_n_layers,
        cfg.t_n_heads,
        cfg.t_dropout,
        cfg.t_attention_dropout,
        cfg.gamma,
        a.variant,
    ).to(device)

    def move(xs):
        return [x.to(device) for x in xs]

    inputs = (move(feats), pos.to(device), move(mps), move(graphs), neighbors)
    info = dict(
        seed=seed,
        graph=meta,
        graph_seconds=prep,
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    return model, inputs, label.to(device), splits, info


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(model, inputs, opt, device):
    def step():
        opt.zero_grad()
        loss = model(*inputs)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite benchmark loss")
        loss.backward()
        opt.step()

    model.train()
    for _ in range(5):
        step()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(20):
        step()
    synchronize(device)
    ms = 1000 * (time.perf_counter() - start) / 20
    peak = (
        torch.cuda.max_memory_allocated(device) / 2**30
        if device.type == "cuda"
        else None
    )
    return dict(step_ms=ms, peak_gpu_gib=peak)


def run(a, cfg, seed, out):
    device = torch.device(a.device)
    model, inputs, label, splits, info = prepare(a, cfg, seed, device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.l2_coef)
    if a.benchmark:
        info.update(benchmark(model, inputs, opt, device))
        return info
    checkpoint = out / "checkpoint.pt"
    best = float("inf")
    wait = 0
    history = []
    synchronize(device)
    start = time.perf_counter()
    for epoch in range(cfg.nb_epochs):
        model.train()
        opt.zero_grad()
        loss = model(*inputs)
        value = loss.item()
        if not np.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        history.append(value)
        # Save the exact parameters that produced the monitored loss.
        if value < best:
            best = value
            info["best_epoch"] = epoch
            wait = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            wait += 1
        if wait == cfg.patience:
            break
        loss.backward()
        opt.step()
        if epoch % 20 == 0:
            print(f"seed={seed} epoch={epoch} loss={value:.6f}", flush=True)
    synchronize(device)
    info.update(training_seconds=time.perf_counter() - start, loss_curve=history)
    model.load_state_dict(
        torch.load(checkpoint, weights_only=True, map_location=device)
    )
    model.eval()
    with torch.no_grad():
        if hasattr(model, "meta_graph_transformer"):
            enc = model.meta_graph_transformer
            enc.capture_hops = True
            model(*inputs)
            info["hops"] = enc.hop_records
        embeds = model.get_embeds(inputs[0], inputs[2])
    np.save(out / "embeddings.npy", embeds.cpu().numpy())
    info["clustering"] = cluster(embeds, label, seed, a.cluster_repeats)
    info["classification"] = classify(
        embeds, label, splits, cfg, a.probe_repeats, a.probe_epochs
    )
    return info


def save(path, record):
    path.write_text(
        json.dumps(record, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )


def main():
    torch.set_num_threads(4)
    a = arguments()
    cfg = config(a)
    out = a.output or ROOT / "runs" / f"{a.dataset}-{a.variant}-{time.time_ns()}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out}", flush=True)
    save(
        out / "config.json",
        dict(config=vars(cfg), options=vars(a), torch=torch.__version__),
    )
    runs = []
    for seed in a.seeds:
        folder = out / f"seed-{seed}"
        folder.mkdir()
        result = run(a, cfg, seed, folder)
        save(folder / "result.json", result)
        runs.append(result)
    summary = summarize(runs, cfg.ratio, a.benchmark)
    save(out / "summary.json", summary)
    table = format_summary(summary, cfg.ratio, a.dataset, a.variant, a.seeds)
    (out / "summary.txt").write_text(table + "\n", encoding="utf-8")
    print()
    print(table)


if __name__ == "__main__":
    main()
