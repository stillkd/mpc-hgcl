"""Construct the consensus graph and its controls without modifying the dataset."""

from pathlib import Path

import numpy as np
import scipy.sparse as sp

SPECS = {
    "acm": ["pap", "psp"],
    "dblp": ["apa", "apcpa", "aptpa"],
    "freebase": ["mam", "mdm", "mwm"],
    "aminer": ["pap", "prp"],
}


def build(root, dataset, variant, graph_seed=0):
    names = SPECS[dataset]
    raw = [sp.load_npz(Path(root) / dataset / (p + ".npz")).tocsr() for p in names]
    binary = []
    for a in raw:
        b = a.astype(bool)
        b.setdiag(False)
        b.eliminate_zeros()
        if (b != b.T).nnz:
            raise ValueError("Asymmetric input: undirected controls not applicable")
        binary.append(b)
    union = binary[0].copy()
    inter = binary[0].copy()
    for b in binary[1:]:
        union = union.maximum(b)
        inter = inter.multiply(b).tocsr()
    inter.eliminate_zeros()
    n = inter.shape[0]
    meta = {
        "variant": variant,
        "graph_seed": graph_seed,
        "candidate": "union",
        "reference_edges": int(inter.nnz // 2),
    }
    # Preserve the full model's actual cached support/weights and self-loop policy.
    cached = Path(root) / dataset / "meta_graph.npz"
    base = sp.load_npz(cached).tocsr() if cached.exists() else raw[0].astype(bool)
    if not cached.exists():
        for a in raw[1:]:
            base = base.multiply(a.astype(bool)).tocsr()
    expected = inter.copy()
    expected.setdiag(np.logical_and.reduce([m.diagonal() != 0 for m in raw]))
    expected.eliminate_zeros()
    if (base != expected).nnz:
        raise ValueError(f"Cached intersection is inconsistent in {cached}")
    loops = np.asarray(base.diagonal()).reshape(-1) != 0
    if variant in ["full", "intersection_no_transformer", "zero_hop_bias"]:
        return [base], meta
    if variant.startswith("single_"):
        p = variant.split("_")[-1]
        return [raw[names.index(p)]], meta
    if variant in ["path_mean", "path_attention"]:
        return raw, meta
    if variant in ["union", "union_no_transformer"]:
        a = union.astype(float)
    elif variant == "soft_consensus":
        a = sum((b.astype(float) for b in binary)) / len(binary)
    elif variant in ["support_topk", "random_edge_matched", "random_degree_matched"]:
        rng = np.random.default_rng(graph_seed)
        candidates = sp.triu(union, k=1).tocoo()
        u, v = candidates.row, candidates.col
        e = inter.nnz // 2
        if variant == "support_topk":
            score = sp.csr_matrix((n, n), dtype=float)
            for original in raw:
                original = original.astype(float).copy()
                original.setdiag(0)
                original.eliminate_zeros()
                degrees = np.asarray(original.sum(1)).ravel()
                inv = np.divide(
                    1.0, degrees, out=np.zeros_like(degrees), where=degrees != 0
                )
                score = score + sp.diags(inv) @ original
            score = (score + score.T) * 0.5
            values = np.asarray(score[u, v]).ravel()
            take = np.lexsort((v, u, -values))[:e]
            u, v = u[take], v[take]
            meta["topk_rule"] = (
                "undirected symmetric sum of row-normalized original weights; lexicographic ties"
            )
        elif variant == "random_edge_matched":
            take = rng.choice(len(u), size=e, replace=False)
            u, v = u[take], v[take]
        else:
            edges = sp.triu(inter, k=1).tocoo()
            pairs = list(zip(edges.row.tolist(), edges.col.tolist()))
            current = set(pairs)
            original = set(pairs)
            accepted = 0
            attempts = 0
            # Exact degrees; restrict new connections to union support.
            for attempts in range(max(1, 20 * len(pairs))):
                if len(pairs) < 2:
                    break
                i, j = rng.choice(len(pairs), 2, replace=False)
                a1, b1 = pairs[i]
                c1, d1 = pairs[j]
                if rng.random() < 0.5:
                    c1, d1 = d1, c1
                if len({a1, b1, c1, d1}) < 4:
                    continue
                x = tuple(sorted((a1, d1)))
                y = tuple(sorted((c1, b1)))
                if x in current or y in current or not union[x] or not union[y]:
                    continue
                current.remove(pairs[i])
                current.remove(pairs[j])
                current.update([x, y])
                pairs[i] = x
                pairs[j] = y
                accepted += 1
                if accepted >= 5 * len(pairs):
                    break
            u = np.array([x[0] for x in pairs], dtype=int)
            v = np.array([x[1] for x in pairs], dtype=int)
            meta.update(
                swaps_attempted=attempts + 1,
                swaps_accepted=accepted,
                changed_fraction=len(original - current) / max(1, len(original)),
            )
        a = sp.coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
        a = (a + a.T).tocsr()
    else:
        raise ValueError(variant)
    a = a.tocsr()
    a.setdiag(loops.astype(float))
    a.eliminate_zeros()
    if variant.startswith("random_"):
        off = a.copy()
        off.setdiag(0)
        off.eliminate_zeros()
        degree_diff = np.asarray(off.getnnz(1) - inter.getnnz(1))
        meta.update(
            actual_edges=int(off.nnz // 2),
            degree_exact=bool(np.all(degree_diff == 0)),
            degree_l1=int(np.abs(degree_diff).sum()),
        )
    return [a], meta


def normalize(a):
    a = a.astype(np.float32).tocoo()
    s = np.asarray(a.sum(1)).ravel()
    inv = np.divide(1.0, np.sqrt(s), out=np.zeros_like(s), where=s > 0)
    return (sp.diags(inv) @ a @ sp.diags(inv)).tocoo()
