# Dataset layout

Place each prepared dataset directly under this directory or supply the parent
directory through `--data`. The source-only distribution contains a checksum
manifest for the archived data. Raw and processed dataset files are separate.
Use only trusted files: the ragged neighbor lists use NumPy object arrays.

| Directory | Target | Path encoder order | Neighbor files | Target features | Maximum positives per anchor |
| --- | --- | --- | --- | --- | ---: |
| acm | paper | PAP, PSP | nei_a, nei_s | p_feat.npz | 5 |
| dblp | author | APA, APCPA, APTPA | nei_p | a_feat.npz | 1000 |
| freebase | movie | MDM, MAM, MWM | nei_d, nei_a, nei_w | identity | 80 |
| aminer | paper | PAP, PRP | nei_a, nei_r | identity | 15 |

ACM uses papers, authors and subjects. DBLP connects authors through papers,
conferences and terms. Freebase connects movies through directors, actors and
writers. AMiner uses papers, authors and references. Keep the path and neighbor
orders in the table when reusing checkpoints.

Each directory needs the following files:

- Lowercase meta-path names with a .npz extension, for example `pap.npz` and
  `psp.npz` on ACM. Each stores a SciPy sparse target-by-target matrix.
- The .npy neighbor lists named above, indexed in target-node order.
- `labels.npy` with one class ID per target node and the indicated feature file
  where applicable. Auxiliary types use identity features.
- `train_K.npy`, `val_K.npy`, `test_K.npy` for K = 20, 40 and 60. These are fixed
  zero-based index arrays. Each split has K training nodes per class and 1000
  nodes each for validation and testing.
- `pos.npz`, a binary positive-pair mask. The HeCo convention ranks nonzero
  candidates by the sum of row-normalized path weights and retains at most the
  dataset-specific number above. The stored mask fixes the selected neighbors,
  including ties and diagonal entries. Each direction uses the same mask row.
  Changing the mask or node order changes the objective.

The optional `meta_graph.npz` caches the elementwise logical intersection of
the binary path supports, including their common diagonal. When absent the
loader computes it in memory. The code checks cached entries before use.
Graph statistics exclude self-loops. The model uses symmetric degree
normalization for propagation.

From the repository root, run `python check_data.py --dataset acm` for a
structural check. Add `--checksums` to compare every archived file, including
auxiliary files and caches, with `data/SHA256SUMS`. A repacked archive can
have different checksums even when its matrices are equivalent.
