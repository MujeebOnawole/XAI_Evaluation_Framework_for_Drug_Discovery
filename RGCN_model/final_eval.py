#!/usr/bin/env python3
"""
Final RGCN evaluation on the fixed test split (group == 'test') of S_aureus.csv.

Every released checkpoint is loaded, run forward on the test molecules, and scored.
Metrics: AUROC, average precision (AP, PR-AUC), precision/recall/F1/MCC at 0.5,
and MCC at the test-set F1-optimal threshold (reported separately).

Usage (from RGCN_model/):
    python final_eval.py --data ../S_aureus.csv --ckpt-dir model_checkpoints --out final_eval_results.json

Expected for the five released checkpoints (CPU, 4,393 test compounds):
    mean AUROC 0.877, AP 0.929, MCC@0.5 0.577; 5-model ensemble 0.898 / 0.943 / 0.601.
"""
import argparse
import glob
import json
import os
import re
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from torch_geometric.data import Batch

warnings.filterwarnings("ignore")

from build_data import construct_mol_graph_from_smiles
from config import Configuration
from model import BaseGNN


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", ckpt.get("hyperparameters", {}))
    cfg = Configuration()
    cfg.num_edge_types = 65  # the released checkpoints have 65 relation slots
    model = BaseGNN(config=cfg,
                    rgcn_hidden_feats=hp.get("rgcn_hidden_feats", [256, 256]),
                    ffn_hidden_feats=hp.get("ffn_hidden_feats", 64),
                    ffn_dropout=hp.get("ffn_dropout", 0.2),
                    rgcn_dropout=hp.get("rgcn_dropout", 0.1),
                    classification=True, num_classes=2)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.eval()


def build_graphs(smiles):
    graphs = []
    for smi in smiles:
        g = construct_mol_graph_from_smiles(smi, smask=[])
        if hasattr(g, "batch"):
            del g.batch
        graphs.append(g)
    return graphs


@torch.no_grad()
def predict(model, graphs, batch_size=256):
    out = []
    for i in range(0, len(graphs), batch_size):
        logits = model(Batch.from_data_list(graphs[i:i + batch_size]).clone())
        logits = logits[0] if isinstance(logits, tuple) else logits
        out.append(torch.sigmoid(logits).view(-1).numpy())
    return np.concatenate(out)


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    prec, rec, thr = precision_recall_curve(y, p)
    f1c = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
    t = float(thr[int(np.argmax(f1c[:-1]))])
    return {"auroc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p)),
            "precision_at_0.5": float(precision_score(y, pred, zero_division=0)),
            "recall_at_0.5": float(recall_score(y, pred, zero_division=0)),
            "f1_at_0.5": float(f1_score(y, pred, zero_division=0)),
            "mcc_at_0.5": float(matthews_corrcoef(y, pred)),
            "f1_optimal_threshold": t,
            "mcc_at_f1_optimal_threshold": float(matthews_corrcoef(y, (p >= t).astype(int)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../S_aureus.csv")
    ap.add_argument("--ckpt-dir", default="model_checkpoints")
    ap.add_argument("--out", default="final_eval_results.json")
    a = ap.parse_args()

    df = pd.read_csv(a.data)
    test = df[df["group"] == "test"].reset_index(drop=True)
    y = test["TARGET"].values.astype(int)
    graphs = build_graphs(test["PROCESSED_SMILES"].tolist())
    print(f"Test compounds: {len(test)} ({int(y.sum())} active)")

    paths = sorted(glob.glob(os.path.join(a.ckpt_dir, "*_best.ckpt")))
    if not paths:
        raise FileNotFoundError(f"No *_best.ckpt files in {a.ckpt_dir}")
    results, probs = {}, []
    for path in paths:
        name = re.search(r"(cv\d+_fold\d+)", os.path.basename(path)).group(1)
        p = predict(load_model(path), graphs)
        probs.append(p)
        results[name] = metrics(y, p)
        print(f"{name}: AUROC {results[name]['auroc']:.4f}  AP {results[name]['average_precision']:.4f}  "
              f"MCC@0.5 {results[name]['mcc_at_0.5']:.4f}")

    keys = ["auroc", "average_precision", "mcc_at_0.5", "mcc_at_f1_optimal_threshold"]
    summary = {k: {"mean": float(np.mean([r[k] for r in results.values()])),
                   "sd": float(np.std([r[k] for r in results.values()], ddof=1)) if len(results) > 1 else 0.0}
               for k in keys}
    ensemble = metrics(y, np.mean(probs, axis=0))
    print(f"\nMean of {len(results)} checkpoints: " +
          "  ".join(f"{k} {summary[k]['mean']:.4f} ± {summary[k]['sd']:.4f}" for k in keys))
    print(f"Ensemble: AUROC {ensemble['auroc']:.4f}  AP {ensemble['average_precision']:.4f}  "
          f"MCC@0.5 {ensemble['mcc_at_0.5']:.4f}")
    with open(a.out, "w") as f:
        json.dump({"n_test": len(test), "per_checkpoint": results,
                   "mean_over_checkpoints": summary, "ensemble": ensemble}, f, indent=2)
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
