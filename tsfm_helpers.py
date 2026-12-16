# tsfm_helpers.py
import numpy as np, pandas as pd, torch, timesfm
from chronos import Chronos2Pipeline

_tfm, _chr = None, None

def timesfm_forecast(contexts, horizon=1):
    global _tfm
    if _tfm is None:
        torch.set_float32_matmul_precision("high")
        _tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            "google/timesfm-2.5-200m-pytorch")
        _tfm.compile(timesfm.ForecastConfig(
            max_context=1024, max_horizon=256, normalize_inputs=True,
            use_continuous_quantile_head=True, force_flip_invariance=True,
            infer_is_positive=False, fix_quantile_crossing=True))
    inputs = [np.asarray(c, dtype=np.float32) for c in contexts]
    point, _ = _tfm.forecast(horizon=int(horizon), inputs=inputs)
    return point[:, -1].tolist()          # forecast at step = horizon

def chronos_forecast(contexts, horizon=1):
    global _chr
    if _chr is None:
        _chr = Chronos2Pipeline.from_pretrained("amazon/chronos-2",
                                                device_map="cpu")  # or "cuda"/"mps"
    ctx = pd.concat([
        pd.DataFrame({"id": k,
                      "timestamp": pd.date_range("2000-01-03", periods=len(c), freq="B"),
                      "target": np.asarray(c, dtype=float)})
        for k, c in enumerate(contexts)], ignore_index=True)
    pred = _chr.predict_df(ctx, prediction_length=int(horizon),
                           quantile_levels=[0.1, 0.5, 0.9],
                           id_column="id", timestamp_column="timestamp",
                           target="target")
    pred = pred.sort_values(["id", "timestamp"])
    return pred.groupby("id")["predictions"].last().reindex(range(len(contexts))).tolist()
