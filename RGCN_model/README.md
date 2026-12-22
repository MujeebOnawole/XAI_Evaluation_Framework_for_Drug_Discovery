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

`final_eval.py` runs a forward pass of each checkpoint.

## Bond encoding: what the checkpoints use

The released checkpoints were trained with this bond encoding:

- All bonds are kept in the graph.
- The relation index is RDKit's bond order cast to an integer: `int(bond.GetBondTypeAsDouble())`. Single = 1, double = 2, triple = 3, and **aromatic (1.5) becomes 1**, the same relation as single bonds.
- 65 relation slots exist in the weight tensors. Only slots 1, 2 and 3 are non-zero in all five checkpoints. Slot 0 and slots 4 to 64 are exactly zero.
- Aromaticity is also carried by the atom feature `atom.GetIsAromatic()`.

The model is based on the substructure-masking RGCN of Wu et al. (2023, *Nat. Commun.* 14, 2585).

### What the code does now

- `build_data.py` still marks aromatic bonds as `-1` in `edge_type`.
- `model.py` maps `-1` to relation 1 before message passing, so inference matches the checkpoints.
- `config.py` sets `num_edge_types = 65`.

A model trained from scratch with this code uses the same encoding as the released checkpoints. If you want to test other aromatic-bond encodings (drop, own relation, or none), change the remap in `RGCNLayer.forward` and `num_edge_types`, and retrain. Checkpoints trained with one encoding must be evaluated with the same encoding.

## Evaluation: `final_eval.py`

`final_eval.py` loads each released checkpoint, runs it on the test set (4,393 compounds, `group == 'test'`) and reports AUROC, average precision (AP, PR-AUC) and MCC at a fixed 0.5 threshold. Test-set metrics of the five released checkpoints (per checkpoint, mean +/- SD and the five-model ensemble) are in `corrected_results/`.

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
- `corrected_results/`: RGCN test metrics (per checkpoint, and the five-checkpoint summary) as CSV
- `rgcn_xai_activity_pairs.py`, `xai_viz_helper.py`, `RGCN_Visualizer.ipynb`: explanations and visualization
- `data_module.py`, `data_wash.py`, `prep_data.py`, `hyper_RGCN.py`: data handling and hyperparameter search
- `rgcn_test_evaluation.py`: legacy script, superseded by `final_eval.py`

## Reference

Wu, Z., Wang, J., Du, H. et al. Chemistry-intuitive explanation of graph neural networks for molecular property prediction with substructure masking. *Nat. Commun.* 14, 2585 (2023). https://doi.org/10.1038/s41467-023-38192-3
