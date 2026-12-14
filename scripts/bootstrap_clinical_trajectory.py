"""Bootstrap the mean clinical valence curves by resampling consultations."""
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parent
DATA = Path("articulo_xhel/08_manuscrito_scientific_reports_final/tables/source_data")
GRID = np.arange(101)
POS = ("joy", "love", "optimism", "trust", "anticipation")
NEG = ("anger", "disgust", "fear", "pessimism", "sadness")


def smooth(values):
    return pd.DataFrame(values.T).rolling(5, center=True, min_periods=1).mean().to_numpy().T


def load_curves(model):
    frame = pd.read_csv(RUN / f"clinical_inference/clinical_turn_predictions_{model}.csv")
    frame["valence"] = (frame[[f"score_{x}" for x in POS]].sum(axis=1)
                        - frame[[f"score_{x}" for x in NEG]].sum(axis=1))/5
    frame = frame[frame.speaker_role.isin(("doctor", "patient"))]
    curves = {"doctor": [], "patient": []}
    for _, conv in frame.groupby("conversation_id", sort=True):
        low, high = conv.turn_index.min(), conv.turn_index.max()
        progress = 100*(conv.turn_index-low)/(high-low)
        for role, records in curves.items():
            role_rows = conv[conv.speaker_role == role].sort_values("turn_index")
            x = progress.loc[role_rows.index].to_numpy()
            records.append(np.interp(GRID, x, role_rows.valence, left=np.nan, right=np.nan))
    return {role: np.array(values) for role, values in curves.items()}


def main():
    xhel = load_curves("xhel")
    base = load_curves("rigoberta_meancls")
    n = len(xhel["doctor"])
    assert n == 42
    weights = np.random.default_rng(20261129).multinomial(n, np.full(n, 1/n), size=10000)
    tables = []
    for role, values in xhel.items():
        valid = np.isfinite(values)
        counts = weights @ valid
        means = np.divide(weights @ np.nan_to_num(values), counts,
                          out=np.full(counts.shape,np.nan), where=counts>0)
        lo, hi = np.nanquantile(smooth(means), [.025,.975], axis=0)
        support = valid.sum(axis=0)
        original = np.divide(np.nansum(values, axis=0), support,
                             out=np.full(101, np.nan), where=support>0)
        base_support = np.isfinite(base[role]).sum(axis=0)
        baseline = np.divide(np.nansum(base[role], axis=0), base_support,
                             out=np.full(101, np.nan), where=base_support>0)
        tables.append(pd.DataFrame(dict(speaker_role=role, progress=GRID,
            xhel_mean=smooth(original[None])[0],
            encoder_mean=smooth(baseline[None])[0],
            ci_low=lo, ci_high=hi, n_conversations=support)).loc[support>0])
    result = pd.concat(tables, ignore_index=True)
    assert len(result)==201 and np.isfinite(result.select_dtypes("number")).all().all()
    result.to_csv(DATA / "xhel_clinical_trajectory_bootstrap.csv", index=False)


if __name__ == "__main__":
    main()
