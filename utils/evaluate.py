"""Original linear-probe protocol with raw repeated results; no fixed-name file writes."""

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    roc_auc_score,
)

from .logreg import LogReg


def classify(embeds, label, splits, args, repeats=50, epochs=200):
    device = embeds.device
    y = label.argmax(-1)
    records = []
    for ratio, (tr, va, te) in zip(args.ratio, zip(*splits)):
        tr, va, te = [a.to(device) for a in (tr, va, te)]
        yt = y[te].cpu().numpy()
        yv = y[va].cpu().numpy()
        for repeat in range(repeats):
            seed = 100000 + repeat
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = LogReg(embeds.shape[1], label.shape[1]).to(device)
            opt = torch.optim.Adam(
                model.parameters(), lr=args.eva_lr, weight_decay=args.eva_wd
            )
            best_ma = best_mi = -1.0
            ma = mi = auc = None
            for epoch in range(epochs):
                opt.zero_grad()
                loss = torch.nn.functional.cross_entropy(model(embeds[tr]), y[tr])
                loss.backward()
                opt.step()
                with torch.no_grad():
                    pv = model(embeds[va]).argmax(1).cpu().numpy()
                    vm = f1_score(yv, pv, average="macro")
                    vi = f1_score(yv, pv, average="micro")
                    if vm > best_ma:
                        best_ma = vm
                        ma = f1_score(
                            yt,
                            model(embeds[te]).argmax(1).cpu().numpy(),
                            average="macro",
                        )
                    if vi > best_mi:
                        best_mi = vi
                        proba = model(embeds[te]).softmax(1).cpu().numpy()
                        mi = f1_score(yt, proba.argmax(1), average="micro")
                        auc = roc_auc_score(yt, proba, multi_class="ovr")
            records.append(
                dict(
                    label_rate=ratio,
                    eval_seed=seed,
                    repeat=repeat,
                    macro_f1=float(ma),
                    micro_f1=float(mi),
                    auc=float(auc),
                )
            )
        print("classification", ratio, "done", flush=True)
    return records


def cluster(embeds, label, seed, repeats=10):
    x = embeds.detach().cpu().numpy()
    y = label.argmax(-1).cpu().numpy()
    records = []
    for i in range(repeats):
        pred = KMeans(
            n_clusters=label.shape[1], n_init=10, random_state=seed + i
        ).fit_predict(x)
        records.append(
            dict(
                eval_seed=seed + i,
                repeat=i,
                nmi=float(
                    normalized_mutual_info_score(y, pred, average_method="arithmetic")
                ),
                ari=float(adjusted_rand_score(y, pred)),
            )
        )
    return records


def summarize(runs, ratios, benchmark=False):
    """Average repeats within each seed, then report the sample SD across seeds."""

    def stats(values):
        return dict(
            mean=float(np.mean(values)),
            sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
        )

    if benchmark:
        return {
            k: stats([r[k] for r in runs])
            for k in ("step_ms", "parameters", "peak_gpu_gib", "graph_seconds")
            if runs[0][k] is not None
        }
    scores = {}
    for k in ratios:
        for metric in ("macro_f1", "micro_f1", "auc"):
            scores[f"{metric}_{k}"] = stats(
                [
                    100
                    * np.mean(
                        [x[metric] for x in r["classification"] if x["label_rate"] == k]
                    )
                    for r in runs
                ]
            )
    for metric in ("nmi", "ari"):
        scores[metric] = stats(
            [100 * np.mean([x[metric] for x in r["clustering"]]) for r in runs]
        )
    return scores


def format_summary(summary, ratios, dataset, variant, seeds):
    """Render the saved means and optional between-seed SDs for a terminal."""

    def score(key, digits=2):
        stat = summary[key]
        mean = f"{stat['mean']:.{digits}f}"
        if stat["sd"] is None:
            return mean
        return f"{mean} ± {stat['sd']:.{digits}f}"

    seed_info = (
        f"seed {seeds[0]}" if len(seeds) == 1 else f"{len(seeds)} seeds | mean ± SD"
    )
    lines = [f"MPC-HGCL  |  {dataset.upper()}  |  {variant}  |  {seed_info}", ""]
    if "step_ms" in summary:
        metrics = [
            ("step_ms", "Step (ms)", 2),
            ("parameters", "Parameters", 0),
            ("peak_gpu_gib", "GPU (GiB)", 2),
            ("graph_seconds", "Graph (s)", 3),
        ]
        cells = [(name, score(key, d)) for key, name, d in metrics if key in summary]
        lines.append("   |   ".join(f"{name} {value}" for name, value in cells))
    else:
        metrics = ("macro_f1", "micro_f1", "auc")
        header = ("Labels/class", "Macro-F1 (%)", "Micro-F1 (%)", "AUC (%)")
        rows = [(str(k), *(score(f"{m}_{k}") for m in metrics)) for k in ratios]
        widths = [max(map(len, col)) for col in zip(header, *rows)]

        def row_text(row):
            return "   ".join(value.rjust(width) for value, width in zip(row, widths))

        lines.extend([row_text(header), "-" * len(row_text(header))])
        lines.extend(row_text(row) for row in rows)
        lines.extend(
            ["", f"Clustering (%)   NMI {score('nmi')}   |   ARI {score('ari')}"]
        )
    return "\n".join(lines)
