import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from model import OSTRANet
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from data import load, preprocess, split

ROOT = Path(__file__).resolve().parent
MULTIPLIERS = (0.5, 0.75, 1.25)
SEEDS = (20260814, 20260815, 20260816)
DROPOUT = 0.3
MAX_EPOCHS = 60
PATIENCE = 8
COHORTS = ("MIMIC", "eICU", "Shuguang")

torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_loader(a, idx, generator_seed=None):
    dataset = torch.utils.data.TensorDataset(
        *[
            torch.from_numpy(a[k][idx]).float()
            for k in [
                "clinical26_z",
                "phenotype_probability",
                "sequence_z",
                "sequence_mask",
                "outcome",
            ]
        ]
    )
    if generator_seed is None:
        return torch.utils.data.DataLoader(dataset, batch_size=2048, shuffle=False)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(generator_seed),
    )


def positive_weight(y, multiplier):
    pos = int(np.asarray(y, int).sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        raise ValueError("Both outcomes are required")
    return float(neg / pos) * multiplier


def predict(model, a, idx, offset):
    model.eval()
    out = []
    with torch.no_grad():
        for batch in make_loader(a, idx):
            out.append(torch.sigmoid(model(*batch[:-1]) - float(offset)).numpy())
    return np.concatenate(out)


def train_epoch(net, loader, opt, crit):
    net.train()
    for batch in loader:
        opt.zero_grad(set_to_none=True)
        loss = crit(net(*batch[:-1]), batch[-1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()


def tune_multiplier(a, ti, vi, multiplier):
    set_seed(20260814)
    net = OSTRANet(DROPOUT)
    pw = positive_weight(a["outcome"][ti], multiplier)
    loader = make_loader(a, ti, 20260814)
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32))
    opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0001)
    best = -float("inf")
    wait = 0
    chosen = None
    for ep in range(1, MAX_EPOCHS + 1):
        train_epoch(net, loader, opt, crit)
        p = predict(net, a, vi, np.log(pw))
        y = a["outcome"][vi]
        score = dict(
            epoch=ep,
            auroc=roc_auc_score(y, p),
            ap=average_precision_score(y, p),
            brier=brier_score_loss(y, p),
        )
        if score["auroc"] > best + 1e-5:
            best = score["auroc"]
            chosen = score
            wait = 0
        else:
            wait += 1
        print("tune", multiplier, ep, round(score["auroc"], 6), flush=True)
        if wait >= PATIENCE:
            break
    return chosen


def refit(a, tr, epochs, multiplier, seed):
    set_seed(seed)
    net = OSTRANet(DROPOUT)
    pw = positive_weight(a["outcome"][tr], multiplier)
    loader = make_loader(a, tr, seed)
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32))
    opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0001)
    for e in range(epochs):
        train_epoch(net, loader, opt, crit)
        if (e + 1) % 10 == 0 or e + 1 == epochs:
            print("refit", seed, e + 1, "/", epochs, flush=True)
    return net, float(np.log(pw))


def main():
    results = ROOT / "results"
    models = ROOT / "models"
    results.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)

    raw = load("MIMIC")
    a = preprocess(raw, "selection")
    tr, hold, ti, vi = split()

    tuned = {}
    for multiplier in MULTIPLIERS:
        tuned[multiplier] = tune_multiplier(a, ti, vi, multiplier)
        print("multiplier", multiplier, tuned[multiplier], flush=True)
    best = max(
        tuned,
        key=lambda m: (tuned[m]["auroc"], tuned[m]["ap"], -tuned[m]["brier"]),
    )
    config = {
        "class_weight_multiplier": best,
        "dropout": DROPOUT,
        "epoch": tuned[best]["epoch"],
        "inner_metrics": tuned[best],
        "candidates": {str(m): tuned[m] for m in MULTIPLIERS},
    }
    (results / "selected_config.json").write_text(json.dumps(config, indent=2))
    print("selected", best, "epoch", config["epoch"], flush=True)

    a = preprocess(raw)
    nets = []
    for seed in SEEDS:
        net, offset = refit(a, tr, config["epoch"], best, seed)
        torch.save(
            {
                "state_dict": net.state_dict(),
                "dropout": DROPOUT,
                "class_weight_multiplier": best,
                "epoch": config["epoch"],
                "seed": seed,
                "offset": offset,
            },
            models / f"seed{seed}.pt",
        )
        nets.append((net, offset))

    rows = []
    for cohort in COHORTS:
        data = load(cohort)
        v = preprocess(data)
        ix = hold if cohort == "MIMIC" else np.arange(len(data["outcome"]))
        y = v["outcome"][ix]
        p = np.mean([predict(net, v, ix, offset) for net, offset in nets], axis=0)
        rows.append(
            dict(
                cohort=cohort,
                n=len(y),
                events=int(y.sum()),
                auroc=roc_auc_score(y, p),
                ap=average_precision_score(y, p),
                brier=brier_score_loss(y, p),
            )
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(results / "training_metrics.csv", index=False)
    print(metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
