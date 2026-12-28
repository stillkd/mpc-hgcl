"""Fixed target-node splits and graph inputs for MPC-HGCL."""

import numpy as np
import scipy.sparse as sp
import torch

from .consensus_graph import build, normalize

# The order here determines which learned GCN processes each path.
INPUTS = {
    "acm": ("as", "p", ("pap", "psp")),
    "dblp": ("p", "a", ("apa", "apcpa", "aptpa")),
    "aminer": ("ar", None, ("pap", "prp")),
    "freebase": ("daw", None, ("mdm", "mam", "mwm")),
}
GRAPH_VARIANTS = (
    "union",
    "soft_consensus",
    "support_topk",
    "random_edge_matched",
    "random_degree_matched",
    "path_mean",
    "path_attention",
)


def sparse(x):
    coo = x.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.from_numpy(coo.data), coo.shape)


def normalize_path(adj):
    adj = adj.tocoo()
    degree = np.asarray(adj.sum(1)).ravel()
    with np.errstate(divide="ignore"):
        inv = np.power(degree, -0.5)
    inv[np.isinf(inv)] = 0
    diagonal = sp.diags(inv)
    return adj.dot(diagonal).transpose().dot(diagonal).tocoo()


def feature(matrix):
    rows = np.array(matrix.sum(1))
    with np.errstate(divide="ignore"):
        inv = np.power(rows, -1).ravel()
    inv[np.isinf(inv)] = 0
    return torch.FloatTensor(sp.diags(inv).dot(matrix).todense())


def load_data(root, cfg):
    folder = root / cfg.dataset
    types, attr, paths = INPUTS[cfg.dataset]
    labels = np.load(folder / "labels.npy").ravel()
    _, y = np.unique(labels, return_inverse=True)
    label = torch.nn.functional.one_hot(torch.as_tensor(y, dtype=torch.long)).float()
    if len(y) != cfg.type_num[0]:
        raise ValueError("Unexpected target node count")
    # The original neighbor lists are ragged object arrays from trusted datasets.
    nei = [
        [
            torch.LongTensor(row)
            for row in np.load(folder / f"nei_{t}.npy", allow_pickle=True)
        ]
        for t in types
    ]
    n = cfg.type_num[0]
    if attr is None:
        x = torch.eye(n)
    else:
        raw = sp.load_npz(folder / f"{attr}_feat.npz")
        x = feature(raw.astype("float32") if cfg.dataset == "dblp" else raw)
    feats = [x] + [torch.eye(k) for k in cfg.type_num[1 : 1 + len(types)]]
    mps = [
        sparse(normalize_path(sp.load_npz(folder / f"{name}.npz"))) for name in paths
    ]
    mask = sp.load_npz(folder / "pos.npz")
    if mask.shape != (n, n) or np.any(mask.tocsr().getnnz(axis=1) == 0):
        raise ValueError("Expected a nonempty positive set for every target node")
    splits = [
        [torch.LongTensor(np.load(folder / f"{s}_{k}.npy")) for k in cfg.ratio]
        for s in ("train", "val", "test")
    ]
    return nei, feats, mps, sparse(mask), label, splits


def propagation(root, cfg, variant, graph_seed):
    if variant == "two_view":
        return [], {}
    rule = variant if variant in GRAPH_VARIANTS else "full"
    graphs, meta = build(root, cfg.dataset, rule, graph_seed)
    return [sparse(normalize(g)) for g in graphs], meta
