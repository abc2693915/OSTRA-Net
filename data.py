import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PREPROCESSING = ROOT / "preprocessing.json"


def load(cohort):
    with np.load(DATA / f"{cohort}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def preprocess(a, part="final"):
    spec = json.loads(PREPROCESSING.read_text())[part]
    x = np.asarray(a["clinical26_raw"], dtype=float)
    x = np.where(np.isnan(x), spec["clinical_median"], x)
    feat = ((x - spec["clinical_center"]) / spec["clinical_scale"]).astype(np.float32)
    seq = np.asarray(a["sequence_raw"], dtype=float)
    mask = np.asarray(a["sequence_mask"], dtype=bool)
    seq = np.where(mask, (seq - spec["sequence_center"]) / spec["sequence_scale"], 0.0).astype(
        np.float32
    )
    return {
        "clinical26_z": feat,
        "phenotype_probability": a["phenotype_probability"].astype(np.float32),
        "sequence_z": seq,
        "sequence_mask": a["sequence_mask"].astype(np.float32),
        "outcome": a["outcome"],
    }


def split():
    d = pd.read_csv(DATA / "Mortality_Split.csv")
    inner = pd.read_csv(DATA / "Inner_Split.csv")
    return (
        np.flatnonzero(d.mortality_partition.eq("development_70pct")),
        np.flatnonzero(d.mortality_partition.eq("internal_validation_30pct")),
        inner.loc[inner.subset.eq("inner_train"), "array_index"].to_numpy(),
        inner.loc[inner.subset.eq("inner_tune"), "array_index"].to_numpy(),
    )
