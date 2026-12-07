"""Etapa 2A: Pré-processamento estritamente causal para o Router Evangelion.

Todas as funções utilizam exclusivamente amostras passadas (t <= t_now):
  - Detecção causal de inserção da placa/amostra
  - Filtro causal anti-spikes (Hampel vetorizado com shift(1))
  - Janelas de baseline configuráveis ([0.5, 1.5] ou [1.0, 3.0] min pós-inserção)
  - Transformações ópticas: ratio (S/S0) e log_ratio (Beer-Lambert: 1 + log(S/S0))
  - Suavizadores causais: SMA (média móvel) e LocalLinear (zero atraso de fase em rampas)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PrepSpec:
    name: str
    primary_channel: str           # "red" | "green" | "blue"
    baseline_window: tuple[float, float] = (0.5, 1.5)
    norm_mode: str = "ratio"       # "ratio" | "log_ratio"
    smoother: str = "sma_0.8"      # "sma_0.8" | "local_linear_1.0"
    despike: bool = True


def causal_despike(values: np.ndarray, window: int = 9, k_mad: float = 6.0, min_tol: float = 40.0) -> np.ndarray:
    """Remove picos isolados de forma estritamente causal usando apenas amostras passadas."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 5:
        return x.copy()
    s = pd.Series(x)
    s_prev = s.shift(1)
    med = s_prev.rolling(window=window, min_periods=3).median()
    scale = (s_prev - med).abs().rolling(window=window, min_periods=3).mean().to_numpy() * 1.2533
    med_arr = med.to_numpy()
    tol = np.maximum(k_mad * np.nan_to_num(scale, nan=0.0), min_tol)
    prev_val = s_prev.to_numpy()
    is_spike = (np.arange(n) >= 3) & np.isfinite(med_arr) & (np.abs(x - med_arr) > tol) & (np.abs(x - prev_val) > tol)
    return np.where(is_spike, med_arr, x)


def detect_plate_insertion_causal(df: pd.DataFrame, sustain: int = 3) -> tuple[float, int]:
    """Detecta causalmente o salto de inserção da placa/amostra no canal Red (quando presente)."""
    if "red" not in df.columns or df.empty:
        return float(df["time_min"].iloc[0]) if not df.empty else 0.0, 0

    red = df["red"].to_numpy(dtype=float)
    times = df["time_min"].to_numpy(dtype=float)
    r_init = float(np.median(red[: min(5, len(red))]))

    if r_init < 2000.0:
        threshold = 3000.0
    elif 3500.0 <= r_init <= 5500.0:
        threshold = 2.5 * r_init
    else:
        return float(times[0]), 0

    count = 0
    for i, val in enumerate(red):
        if val >= threshold:
            count += 1
            if count >= sustain:
                idx = i - sustain + 1
                return float(times[idx]), idx
        else:
            count = 0
    return float(times[0]), 0


def causal_sma(values: np.ndarray, times: np.ndarray, win_min: float = 0.8) -> np.ndarray:
    """Média móvel estritamente causal vetorizada em [t - win_min, t]."""
    v = np.asarray(values, dtype=float)
    t = np.asarray(times, dtype=float)
    n = len(v)
    if n <= 1:
        return v.copy()
    left = np.searchsorted(t, t - win_min, side="left")
    csum = np.concatenate(([0.0], np.cumsum(v)))
    counts = np.arange(n) - left + 1
    return (csum[1:] - csum[left]) / counts


def causal_local_linear(values: np.ndarray, times: np.ndarray, win_min: float = 1.0) -> np.ndarray:
    """Regressão linear local causal avaliada na borda direita t[i] (zero atraso de fase em rampas)."""
    v = np.asarray(values, dtype=float)
    t = np.asarray(times, dtype=float)
    n = len(v)
    out = v.copy()
    left = np.searchsorted(t, t - win_min, side="left")

    cs_1 = np.concatenate(([0.0], np.cumsum(np.ones(n))))
    cs_t = np.concatenate(([0.0], np.cumsum(t)))
    cs_t2 = np.concatenate(([0.0], np.cumsum(t * t)))
    cs_y = np.concatenate(([0.0], np.cumsum(v)))
    cs_ty = np.concatenate(([0.0], np.cumsum(t * v)))

    r = np.arange(1, n + 1)
    cnt = cs_1[r] - cs_1[left]
    st = cs_t[r] - cs_t[left]
    st2 = cs_t2[r] - cs_t2[left]
    sy = cs_y[r] - cs_y[left]
    sty = cs_ty[r] - cs_ty[left]

    denom = cnt * st2 - st * st
    valid = (cnt >= 3) & (denom > 1e-8)
    slope = np.zeros(n)
    intercept = np.zeros(n)
    slope[valid] = (cnt[valid] * sty[valid] - st[valid] * sy[valid]) / denom[valid]
    intercept[valid] = (sy[valid] - slope[valid] * st[valid]) / cnt[valid]
    out[valid] = intercept[valid] + slope[valid] * t[valid]
    return out


def causal_slope(times: np.ndarray, values: np.ndarray, win_min: float) -> float:
    """Inclinação linear causal nos últimos `win_min` minutos."""
    if len(times) < 2:
        return 0.0
    mask = times >= times[-1] - win_min
    if mask.sum() < 2:
        return float((values[-1] - values[-2]) / max(times[-1] - times[-2], 1e-4))
    tw = times[mask] - times[mask][0]
    yw = values[mask]
    if tw[-1] < 1e-4:
        return 0.0
    return float(np.polyfit(tw, yw, 1)[0])


def apply_smoother(values: np.ndarray, times: np.ndarray, smoother: str) -> np.ndarray:
    if smoother == "none":
        return np.asarray(values, dtype=float).copy()
    if smoother.startswith("sma_"):
        return causal_sma(values, times, float(smoother.split("_")[1]))
    if smoother.startswith("local_linear_"):
        return causal_local_linear(values, times, float(smoother.split("_")[2]))
    raise ValueError(f"Suavizador desconhecido: {smoother}")


def preprocess_series_causal(prefix: pd.DataFrame, spec: PrepSpec) -> tuple[pd.DataFrame, dict[str, float]]:
    """Aplica o pipeline de pré-processamento estritamente causal definido por `PrepSpec`."""
    df = prefix.copy()
    if df.empty:
        return df, {"t_plate": 0.0}

    t_plate, start_idx = detect_plate_insertion_causal(df) if "red" in df.columns else (float(df["time_min"].iloc[0]), 0)
    sub = df.iloc[start_idx:].copy().reset_index(drop=True)
    t_rel = (sub["time_min"] - t_plate).to_numpy(dtype=float)
    sub["t_rel"] = t_rel

    dt = float(np.median(np.diff(t_rel))) if len(t_rel) > 2 else 0.1
    b_lo, b_hi = spec.baseline_window
    # Para cadência lenta (dt >= 0.1 min, ex.: Sep9/Sep23), garantir janela mínima de 2 min
    if dt >= 0.1:
        b_lo, b_hi = 0.0, max(2.0, b_hi)

    bm = (t_rel >= b_lo) & (t_rel <= b_hi)
    if bm.sum() < 3:
        bm = np.arange(len(sub)) < min(len(sub), 10)

    info: dict[str, float] = {"t_plate": float(t_plate), "cadence_min": dt}
    avail = [c for c in ("red", "green", "blue") if c in sub.columns]

    for ch in avail:
        raw = sub[ch].to_numpy(dtype=float)
        init_med = float(np.median(raw[: min(15, len(raw))]))
        tol = max(15.0, 0.03 * abs(init_med))
        cleaned = causal_despike(raw, window=9, k_mad=6.0, min_tol=tol) if spec.despike else raw.copy()
        smoothed = apply_smoother(cleaned, t_rel, spec.smoother)
        s0 = float(np.median(smoothed[bm]))
        s0 = s0 if abs(s0) > 1e-6 else 1.0
        info[f"{ch}_0"] = s0

        ratio = np.clip(smoothed / s0, 1e-3, None)
        if spec.norm_mode == "log_ratio":
            norm = 1.0 + np.log(ratio)
        else:
            norm = ratio

        sub[f"{ch}_clean"] = smoothed
        sub[f"{ch}_norm"] = norm

    # Definir canal primário normalizado (`P_norm`)
    p_ch = spec.primary_channel if spec.primary_channel in avail else avail[0]
    sub["P_norm"] = sub[f"{p_ch}_norm"]
    info["P0"] = info[f"{p_ch}_0"]
    return sub, info
