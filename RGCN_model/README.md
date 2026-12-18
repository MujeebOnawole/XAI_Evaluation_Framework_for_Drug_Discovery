# RGCN model

Relational graph convolutional network (RGCN) for *S. aureus* activity classification, with occlusion-based substructure masking for explanations.

## Quick facts

| Item | Value |
|---|---|
| Framework | PyTorch Geometric, PyTorch Lightning |
| Node features | 40 per atom (includes the aromatic flag, hybridization, chirality) |
| Relation slots in the released checkpoints | 65 (`num_edge_types = 65`) |
| Relations that carry weights | 1, 2, 3 (single and aromatic, double, triple) |
| RGCN layers | 2 x 256 hidden, ffn 64, dropout 0.1 / 0.2 |
| Released checkpoints | 5 (`model_checkpoints/`, also on Zenodo) |
| Test set | `group == 'test'` in `S_aureus.csv` (4,393 compounds) |

## Reproduce the test-set results

```bash
cd RGCN_model
python final_eval.py --data ../S_aureus.csv --ckpt-dir model_checkpoints
```

Verified output on CPU for the five released checkpoints:

| | AUROC | AP (PR-AUC) | MCC at 0.5 |
|---|---|---|---|
| Mean of 5 checkpoints | 0.877 +/- 0.002 | 0.929 +/- 0.002 | 0.577 +/- 0.008 |
| 5-model ensemble | 0.898 | 0.943 | 0.601 |

`final_eval.py` runs a forward pass of each checkpoint. An earlier version of this file did not (see "Correction" below).

## Bond encoding: what the checkpoints use

The released checkpoints were trained with this bond encoding:

- All bonds are kept in the graph.
- The relation index is RDKit's bond order cast to an integer: `int(bond.GetBondTypeAsDouble())`. Single = 1, double = 2, triple = 3, and **aromatic (1.5) becomes 1**, the same relation as single bonds.
- 65 relation slots exist in the weight tensors. Only slots 1, 2 and 3 are non-zero in all five checkpoints. Slot 0 and slots 4 to 64 are exactly zero.
- Aromaticity is also carried by the atom feature `atom.GetIsAromatic()`.

How this came about: the model was ported to PyTorch Geometric from the substructure-masking RGCN of Wu et al. (2023, *Nat. Commun.* 14, 2585; see Reference), which is built on DGL. In the port, the relation index came directly from the integer cast of the RDKit bond order. That cast, not a separate design decision, is what put aromatic bonds on the single-bond relation. The study here did **not** compare aromatic-bond encodings. No ablation of aromatic edges is reported in the paper.

### What the repository previously said, and why it was wrong

An earlier version of this README, of `build_data.py` and of `config.py` described the model as an "intentional 3-edge design" in which aromatic bonds receive an undefined type (-1) and are **removed** from message passing, with `num_edge_types = 3` or `4`. It also said the old checkpoints were "fully compatible" with that code. That was incorrect:

- The released checkpoints do not drop aromatic bonds. They send them to relation 1.
- Evaluating the released checkpoints with aromatic bonds removed gives different predictions: the mean AUROC of the five checkpoints falls from 0.877 to 0.728, and for `CHEMBL1818708` the ensemble probability falls from 0.975 to 0.807 (the value `RGCN_Visualizer.ipynb` gave with the old code). This is a mismatch between how the weights were trained and how they were run. It is not a comparison of aromatic-bond encodings, which would need a model retrained under each encoding. This repository does not make that comparison.
- `num_edge_types = 3` or `4` does not load the 65-slot checkpoints.

### What the code does now

- `build_data.py` still marks aromatic bonds as `-1` in `edge_type`.
- `model.py` maps `-1` to relation 1 before message passing, so inference matches the checkpoints.
- `config.py` sets `num_edge_types = 65`.

A model trained from scratch with this code uses the same encoding as the released checkpoints. If you want to test other aromatic-bond encodings (drop, own relation, or none), change the remap in `RGCNLayer.forward` and `num_edge_types`, and retrain. Checkpoints trained with one encoding must be evaluated with the same encoding.

## Correction: `final_eval.py`

A previous version of `final_eval.py` (the version released with the paper, lines 294 to 316) loaded each checkpoint with `torch.load` but did not run it. Its predictions were placeholders generated from random noise mixed with the test labels. The RGCN values reported in the paper therefore do not describe the trained models. The five released checkpoints are genuine trained models. They were selected using the placeholder scores, not their real test performance.

| RGCN | AUROC | AP (labelled "Precision" in the paper) | MCC |
|---|---|---|---|
| Previously reported, Table 1 (25-run mean +/- SD) | 0.901 +/- 0.068 | 0.947 +/- 0.038 | 0.623 +/- 0.150 |
| Previously reported, Table S7 (5 released checkpoints) | 0.968 | n/a | 0.785 |
| **Corrected: mean +/- SD of the 5 released checkpoints** | **0.877 +/- 0.002** | **0.929 +/- 0.002** | **0.577 +/- 0.008** (at 0.5) |
| **Corrected: 5-model ensemble** | **0.898** | **0.943** | **0.601** (at 0.5) |

The corrected values come from `final_eval.py` as it is now, and agree with an independent evaluation of the same checkpoints by Liang et al. (*Pharmaceuticals* 2026, 19, 2008). The RF and CNN evaluation scripts run genuine forward passes and are unaffected. The four-tier XAI evaluation scripts (`evaluate_SR.py`, `evaluate_CS.py`, `evaluate_IC.py`, `evaluate_MI.py`) read only the saved explanation outputs, not `final_eval.py`, so Tables 2 to 5 and the XAI figures are unaffected.

## Other notes

- **Checkpoint weights.** `RGCN_CV.py` saves the model state after the final training epoch (100), not the best-validation epoch. The five released checkpoints therefore hold final-epoch weights (`num_batches_tracked = 21,900`).
- **MCC threshold.** The metrics above use a fixed 0.5 threshold. `final_eval.py` also reports MCC at the test-set F1-optimal threshold, as a separate field.
- **Column naming.** The "Precision" column in the paper's Table 1 is average precision (PR-AUC).

## Files

- `model.py`: RGCN architecture (aromatic `-1` mapped to relation 1)
- `build_data.py`: graph construction
- `config.py`: configuration (`num_edge_types = 65`)
- `RGCN_CV.py`: cross-validation training
- `final_eval.py`: test-set evaluation of the released checkpoints
- `corrected_results/`: corrected RGCN test metrics (per checkpoint, and the corrected Table 1 row) as CSV
- `rgcn_xai_activity_pairs.py`, `xai_viz_helper.py`, `RGCN_Visualizer.ipynb`: explanations and visualization
- `data_module.py`, `data_wash.py`, `prep_data.py`, `hyper_RGCN.py`: data handling and hyperparameter search
- `rgcn_test_evaluation.py`: legacy script, superseded by `final_eval.py`

## Reference

Wu, Z., Wang, J., Du, H. et al. Chemistry-intuitive explanation of graph neural networks for molecular property prediction with substructure masking. *Nat. Commun.* 14, 2585 (2023). https://doi.org/10.1038/s41467-023-38192-3
