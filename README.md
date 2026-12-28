# MPC-HGCL

**Meta-Path Consensus-Enhanced Heterogeneous Graph Contrastive Learning**

This repository implements MPC-HGCL for node classification and clustering on ACM, DBLP, Freebase and AMiner.

## Quick start

Use Python 3.10 and follow the [data guide](data/README.md) to prepare your datasets.

```bash
python -m pip install -r requirements.txt
python main.py
```

By default, MPC-HGCL trains once on ACM using [its configuration](configs/acm.json). Results are saved in `runs/`.

Select another dataset with `--dataset dblp`, `--dataset freebase` or `--dataset aminer`. Use `--seed 42` to override its default seed. To reproduce the five training seeds in the paper, add `--seeds 0 1 2 3 4`.
