"""Pré-processamento estritamente causal de séries ópticas de coagulação.

Todas as funções deste módulo operam EXCLUSIVAMENTE sobre o prefixo observado
até o instante atual (t <= t_now). Nenhuma janela centrada, interpolação futura
ou estatística global do ensaio é utilizada.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def causal_despike(values: np.ndarray, window: int = 9, k_mad: float = 6.0, min_tol: float = 40.0) -> np.ndarray:
    """Remove picos isolados de forma estritamente causal (usa apenas amostras passadas).

    Implementação vetorizada usando janela passada deslocada (`shift(1)`): compara `x[i]`
    contra a mediana da janela bruta `x[i-window:i]` e contra `x[i-1]`, impedindo
    qualquer vazamento futuro ou travamento em rampas suaves.
    """
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 5:
        return x.copy()

    s = pd.Series(x)
    s_prev = s.shift(1)
    med = s_prev.rolling(window=window, min_periods=3).median()
    # Escala causal rápida (desvio médio absoluto em relação à mediana passada)
    scale = (s_prev - med).abs().rolling(window=window, min_periods=3).mean().to_numpy() * 1.2533
    med_arr = med.to_numpy()
    tol = np.maximum(k_mad * np.nan_to_num(scale, nan=0.0), min_tol)

    prev_val = s_prev.to_numpy()
    is_spike = (np.arange(n) >= 3) & np.isfinite(med_arr) & (np.abs(x - med_arr) > tol) & (np.abs(x - prev_val) > tol)
    out = np.where(is_spike, med_arr, x)
    return out


def detect_plate_insertion_causal(
    df: pd.DataFrame,
    sustain: int = 3,
) -> tuple[float, int]:
    """Detecta causalmente o instante de inserção da placa/amostra no sensor QY-31.

    - Regime Nov18/Dec2: sinal pré-placa Red ~1040 -> salto sustentado > 3000.
    - Regime Oct30: sinal pré-placa Red ~4100-4600 -> salto sustentado > 2.5 * Red_inicial (~11000+).
    - Se já inicia com amostra inserida (ex.: Oct30/log8, Nov18/Rodada_2, Sep23), retorna índice 0.
    """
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


def preprocess_prefix_causal(
    prefix: pd.DataFrame,
    has_rgb: bool = True,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Pré-processa causalmente um prefixo observado até t_now.

    Retorna:
      - DataFrame pós-inserção da placa com colunas limpas e razões normalizadas:
        `time_min`, `t_rel`, `blue_clean`, `B_norm`, e (se RGB) `red_clean`, `green_clean`,
        `R_norm`, `G_norm`, `RG_ratio`, `RB_ratio`.
      - Dicionário `info` com `t_plate`, `plate_detected`, `R0`, `G0`, `B0`.
    """
    df = prefix.copy()
    if df.empty:
        return df, {"t_plate": 0.0, "plate_detected": 0.0}

    t_plate, start_idx = detect_plate_insertion_causal(df) if has_rgb else (float(df["time_min"].iloc[0]), 0)
    plate_detected = 1.0 if (not has_rgb or float(df["red"].iloc[start_idx]) >= 3000.0) else 0.0

    sub = df.iloc[start_idx:].copy().reset_index(drop=True)
    sub["t_rel"] = sub["time_min"] - t_plate

    # Tolerância mínima adaptada à escala do canal
    b_raw = sub["blue"].to_numpy(dtype=float)
    b_scale = max(10.0, 0.05 * float(np.median(b_raw[: min(15, len(b_raw))])))
    sub["blue_clean"] = causal_despike(b_raw, window=11, k_mad=6.0, min_tol=b_scale)

    # Janela de baseline inicial estável (causal):
    # Para alta cadência (dt < 0.05 min, como Nov18/Dec2): [0.15, 0.75] min pós-placa
    # (pula o transiente inicial de ~5-10s ao colocar a placa).
    # Para cadência média/lenta (Oct30, Sep23, Sep9): [0.0, 2.0] min.
    dt = float(np.median(np.diff(sub["t_rel"]))) if len(sub) > 2 else 0.1
    if has_rgb and dt < 0.03:
        base_mask = (sub["t_rel"] >= 0.15) & (sub["t_rel"] <= 0.75)
        if base_mask.sum() < 5:
            base_mask = sub.index < min(len(sub), 20)
    else:
        base_mask = (sub["t_rel"] >= 0.0) & (sub["t_rel"] <= 2.0)
        if base_mask.sum() < 3:
            base_mask = sub.index < min(len(sub), 5)

    b0 = float(np.median(sub.loc[base_mask, "blue_clean"]))
    b0 = b0 if abs(b0) > 1e-6 else 1.0
    sub["B_norm"] = sub["blue_clean"] / b0

    info: dict[str, float] = {
        "t_plate": float(t_plate),
        "plate_detected": float(plate_detected),
        "B0": b0,
    }

    if has_rgb and {"red", "green"}.issubset(sub.columns):
        r_raw = sub["red"].to_numpy(dtype=float)
        g_raw = sub["green"].to_numpy(dtype=float)
        r_scale = max(50.0, 0.03 * float(np.median(r_raw[: min(15, len(r_raw))])))
        g_scale = max(20.0, 0.03 * float(np.median(g_raw[: min(15, len(g_raw))])))

        sub["red_clean"] = causal_despike(r_raw, window=11, k_mad=6.0, min_tol=r_scale)
        sub["green_clean"] = causal_despike(g_raw, window=11, k_mad=6.0, min_tol=g_scale)

        r0 = float(np.median(sub.loc[base_mask, "red_clean"]))
        g0 = float(np.median(sub.loc[base_mask, "green_clean"]))
        r0 = r0 if abs(r0) > 1e-6 else 1.0
        g0 = g0 if abs(g0) > 1e-6 else 1.0

        sub["R_norm"] = sub["red_clean"] / r0
        sub["G_norm"] = sub["green_clean"] / g0
        sub["RG_ratio"] = sub["R_norm"] / np.clip(sub["G_norm"], 1e-3, None)
        sub["RB_ratio"] = sub["R_norm"] / np.clip(sub["B_norm"], 1e-3, None)

        info["R0"] = r0
        info["G0"] = g0

    return sub, info
