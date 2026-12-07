"""Laboratório sistemático e estritamente causal de pré-processamento e correção óptica.

Avalia diferentes técnicas de pré-processamento ANTES do algoritmo de previsão:
  1. Despike / outliers: none, hampel_causal, median_causal, diff_clip_causal
  2. Baseline inicial (S0): [0.15, 0.75], [0.5, 1.5], [1.0, 3.0], p10_[0.2, 3.0]
  3. Correção / normalização óptica: ratio (S/S0), dark_subtract ((S-S_dark)/(S0-S_dark)),
     log_ratio (Beer-Lambert), delta_abs (S-S0), chromatic (R/(R+G+B))
  4. Filtragem / suavização causal: sma_0.8, sma_1.5, ema_0.25, local_linear_1.0 (zero phase lag),
     rolling_median_0.8

Mantém fixos 3 algoritmos de referência:
  - Limiar_Red_Puro (físico puro)
  - Campea_Precisao (Huber direct_cut compact_r_b_10 alpha=40)
  - Campea_Alarme_Seguro (Huber direct_cut all_24 alpha=8 + 15% KNN + margem 0.7)

Testa em 4 protocolos rigorosos: LOO_Dec2, LODO_Dec2, Incremental_Nov18_plus_Dec2 e Transfer_Nov18_to_Dec2.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.algorithms import _causal_slope, _causal_smooth
from src.data_loader import ROOT, Trial, load_dec2, load_nov18
from src.evaluation import POST_CUT_WINDOW_MIN, STEP_MIN
from src.optimize_best_model import FEATURE_SETS, extract_features_with_smooth, knn_predict_series
from src.preprocessing import causal_despike, detect_plate_insertion_causal


OUT_PREP = ROOT / "output" / "preprocessing_lab"
OUT_GRAFICOS = ROOT / "gráficos"


@dataclass(frozen=True)
class PrepConfig:
    name: str
    despike: str = "hampel"       # none | hampel | median9 | diff_clip
    baseline: str = "0.15_0.75"   # 0.15_0.75 | 0.5_1.5 | 1.0_3.0 | p10_0.2_3.0
    norm_mode: str = "ratio"      # ratio | dark_subtract | log_ratio | delta_abs | chromatic
    smoother: str = "sma_0.8"     # none | sma_0.5 | sma_0.8 | sma_1.5 | ema_0.25 | local_linear_1.0 | rmed_0.8


def _despike_series(x: np.ndarray, mode: str, min_tol: float) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if mode == "none" or len(arr) < 5:
        return arr.copy()
    if mode == "hampel":
        return causal_despike(arr, window=9, k_mad=6.0, min_tol=min_tol)
    if mode == "median9":
        return pd.Series(arr).rolling(window=9, min_periods=1).median().to_numpy(dtype=float)
    if mode == "diff_clip":
        # Inspirado na planilha de Nov18: limita passo instantâneo máximo causalmente
        out = arr.copy()
        max_step = max(min_tol, 0.02 * float(np.median(arr[: min(20, len(arr))])))
        for i in range(1, len(out)):
            diff = out[i] - out[i - 1]
            if abs(diff) > max_step:
                out[i] = out[i - 1] + np.sign(diff) * max_step
        return out
    raise ValueError(mode)


def _causal_ema(values: np.ndarray, times: np.ndarray, tau_min: float) -> np.ndarray:
    """Filtro passa-baixa exponencial causal (constante de tempo tau_min)."""
    v = np.asarray(values, dtype=float)
    t = np.asarray(times, dtype=float)
    out = np.empty_like(v)
    out[0] = v[0]
    for i in range(1, len(v)):
        dt = max(1e-4, t[i] - t[i - 1])
        alpha = 1.0 - np.exp(-dt / max(tau_min, 1e-3))
        out[i] = alpha * v[i] + (1.0 - alpha) * out[i - 1]
    return out


def _causal_local_linear(values: np.ndarray, times: np.ndarray, win_min: float = 1.0) -> np.ndarray:
    """Regressão linear local causal avaliada na borda direita t[i] (zero atraso de fase em rampas)."""
    v = np.asarray(values, dtype=float)
    t = np.asarray(times, dtype=float)
    n = len(v)
    out = v.copy()
    left = np.searchsorted(t, t - win_min, side="left")
    # Pré-somas vetorizadas para OLS O(n)!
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


def _apply_smoother(values: np.ndarray, times: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return np.asarray(values, dtype=float).copy()
    if mode.startswith("sma_"):
        w = float(mode.split("_")[1])
        return _causal_smooth(values, times, win_min=w)
    if mode.startswith("ema_"):
        tau = float(mode.split("_")[1])
        return _causal_ema(values, times, tau_min=tau)
    if mode.startswith("local_linear_"):
        w = float(mode.split("_")[2])
        return _causal_local_linear(values, times, win_min=w)
    if mode.startswith("rmed_"):
        w = float(mode.split("_")[1])
        dt = float(np.median(np.diff(times))) if len(times) > 2 else 0.02
        k = max(3, int(round(w / max(dt, 1e-3))))
        return pd.Series(values).rolling(window=k, min_periods=1).median().to_numpy(dtype=float)
    raise ValueError(mode)


def preprocess_with_config(prefix: pd.DataFrame, cfg: PrepConfig) -> tuple[pd.DataFrame, dict[str, float]]:
    """Pré-processamento estritamente causal parametrizado por PrepConfig."""
    df = prefix.copy()
    t_plate, start_idx = detect_plate_insertion_causal(df)

    # Estimar sinal pré-placa (dark / fundo) causalmente se houver leituras antes da inserção
    if start_idx >= 3:
        pre = df.iloc[:start_idx]
        r_dark = float(np.median(pre["red"]))
        g_dark = float(np.median(pre["green"]))
        b_dark = float(np.median(pre["blue"]))
    else:
        # Fallback físico do sensor QY-31 vazio quando já iniciou com placa inserida (ex.: Rodada_2)
        r_dark, g_dark, b_dark = 1040.0, 46.0, 11.0

    sub = df.iloc[start_idx:].copy().reset_index(drop=True)
    t_rel = (sub["time_min"] - t_plate).to_numpy(dtype=float)
    sub["t_rel"] = t_rel

    r_raw = sub["red"].to_numpy(dtype=float)
    g_raw = sub["green"].to_numpy(dtype=float)
    b_raw = sub["blue"].to_numpy(dtype=float)

    r_scale = max(50.0, 0.03 * float(np.median(r_raw[: min(15, len(r_raw))])))
    g_scale = max(20.0, 0.03 * float(np.median(g_raw[: min(15, len(g_raw))])))
    b_scale = max(10.0, 0.05 * float(np.median(b_raw[: min(15, len(b_raw))])))

    r_cl = _despike_series(r_raw, cfg.despike, r_scale)
    g_cl = _despike_series(g_raw, cfg.despike, g_scale)
    b_cl = _despike_series(b_raw, cfg.despike, b_scale)

    # Aplicar suavizador causal sobre os canais limpos
    r_sm = _apply_smoother(r_cl, t_rel, cfg.smoother)
    g_sm = _apply_smoother(g_cl, t_rel, cfg.smoother)
    b_sm = _apply_smoother(b_cl, t_rel, cfg.smoother)

    # Janela causal de baseline
    if cfg.baseline == "0.15_0.75":
        bm = (t_rel >= 0.15) & (t_rel <= 0.75)
        use_p10 = False
    elif cfg.baseline == "0.5_1.5":
        bm = (t_rel >= 0.5) & (t_rel <= 1.5)
        use_p10 = False
    elif cfg.baseline == "1.0_3.0":
        bm = (t_rel >= 1.0) & (t_rel <= 3.0)
        use_p10 = False
    elif cfg.baseline == "p10_0.2_3.0":
        bm = (t_rel >= 0.2) & (t_rel <= 3.0)
        use_p10 = True
    else:
        raise ValueError(cfg.baseline)

    if bm.sum() < 5:
        bm = np.arange(len(sub)) < min(len(sub), 20)

    stat_fn = (lambda a: float(np.percentile(a, 10))) if use_p10 else (lambda a: float(np.median(a)))
    r0 = max(1.0, stat_fn(r_sm[bm]))
    g0 = max(1.0, stat_fn(g_sm[bm]))
    b0 = max(1.0, stat_fn(b_sm[bm]))

    # Correção / normalização óptica
    if cfg.norm_mode == "ratio":
        R_norm = r_sm / r0
        G_norm = g_sm / g0
        B_norm = b_sm / b0
    elif cfg.norm_mode == "dark_subtract":
        R_norm = np.clip(r_sm - r_dark, 10.0, None) / max(10.0, r0 - r_dark)
        G_norm = np.clip(g_sm - g_dark, 5.0, None) / max(5.0, g0 - g_dark)
        B_norm = np.clip(b_sm - b_dark, 5.0, None) / max(5.0, b0 - b_dark)
    elif cfg.norm_mode == "log_ratio":
        R_norm = 1.0 + np.log(np.clip(r_sm / r0, 1e-3, None))
        G_norm = 1.0 + np.log(np.clip(g_sm / g0, 1e-3, None))
        B_norm = 1.0 + np.log(np.clip(b_sm / b0, 1e-3, None))
    elif cfg.norm_mode == "delta_abs":
        R_norm = 1.0 + (r_sm - r0) / 6500.0
        G_norm = 1.0 + (g_sm - g0) / 2100.0
        B_norm = 1.0 + (b_sm - b0) / 950.0
    elif cfg.norm_mode == "chromatic":
        tot = np.clip(r_sm + g_sm + b_sm, 10.0, None)
        rc, gc, bc = r_sm / tot, g_sm / tot, b_sm / tot
        rc0, gc0, bc0 = max(1e-4, stat_fn(rc[bm])), max(1e-4, stat_fn(gc[bm])), max(1e-4, stat_fn(bc[bm]))
        R_norm = rc / rc0
        G_norm = gc / gc0
        B_norm = bc / bc0
    else:
        raise ValueError(cfg.norm_mode)

    sub["red_clean"] = r_sm
    sub["green_clean"] = g_sm
    sub["blue_clean"] = b_sm
    sub["R_norm"] = R_norm
    sub["G_norm"] = G_norm
    sub["B_norm"] = B_norm
    sub["RG_ratio"] = R_norm / np.clip(G_norm, 1e-3, None)
    sub["RB_ratio"] = R_norm / np.clip(B_norm, 1e-3, None)

    info = {"t_plate": float(t_plate), "R0": r0, "G0": g0, "B0": b0, "R_dark": r_dark}
    return sub, info


def evaluate_prep_config(cfg: PrepConfig, nov18: list[Trial], dec2: list[Trial]) -> dict:
    """Avalia uma PrepConfig completa nos 3 algoritmos de referência × 4 protocolos."""
    all_qy = nov18 + dec2
    cache = {}
    r_at_cut_dec2, r_at_cut_nov18 = [], []

    # 1. Pré-processar todas as séries com esta PrepConfig
    preprocessed = {}
    for tr in all_qy:
        sub, info = preprocess_with_config(tr.df, cfg)
        preprocessed[tr.full_id] = (tr, sub, info)
        idx_c = int((sub["time_min"] - tr.cut_min).abs().idxmin())
        val_c = float(sub.loc[idx_c, "R_norm"])
        if tr.campaign == "Dec2":
            r_at_cut_dec2.append(val_c)
        else:
            r_at_cut_nov18.append(val_c)

    r_ref = float(np.median(r_at_cut_dec2 + r_at_cut_nov18))
    cv_dec2 = float(np.std(r_at_cut_dec2) / max(abs(np.mean(r_at_cut_dec2) - 1.0), 1e-4) * 100.0)
    cv_raw_dec2 = float(np.std(r_at_cut_dec2) / max(abs(np.mean(r_at_cut_dec2)), 1e-4) * 100.0)
    cv_raw_nov18 = float(np.std(r_at_cut_nov18) / max(abs(np.mean(r_at_cut_nov18)), 1e-4) * 100.0)

    # 2. Montar cache de features (já suavizadas pelo smoother de PrepConfig -> usa smooth_win=0.01 no extrator!)
    for tid, (tr, sub, info) in preprocessed.items():
        t_plate = float(info["t_plate"])
        cut_log = float(tr.cut_min)
        cut_rel = cut_log - t_plate
        t_arr = sub["time_min"].to_numpy(dtype=float)
        t_end = float(tr.df["time_min"].iloc[-1])
        t_sim_max = min(t_end, cut_log + POST_CUT_WINDOW_MIN)
        t_start = max(float(tr.df["time_min"].iloc[0]) + 4.0, t_plate + 3.0)

        t_qs, t_rels, feats_list, r_vals = [], [], [], []
        for t_q in np.arange(t_start, t_sim_max + 1e-9, STEP_MIN):
            end_i = int(np.searchsorted(t_arr, t_q, side="right"))
            if end_i < 5:
                continue
            pref = sub.iloc[:end_i]
            # Nota: o canal já foi suavizado por cfg.smoother; usamos win=0.05 para não suavizar 2x
            f = extract_features_with_smooth(pref, info, r_ref, smooth_win=0.05)
            t_qs.append(float(t_q))
            t_rels.append(float(pref["t_rel"].iloc[-1]))
            feats_list.append(f)
            r_vals.append(float(pref["R_norm"].iloc[-1]))

        cache[tid] = {
            "campaign": tr.campaign,
            "t_plate": t_plate,
            "cut_log": cut_log,
            "cut_rel": cut_rel,
            "t_q": np.asarray(t_qs, dtype=float),
            "t_rel": np.asarray(t_rels, dtype=float),
            "r_val": np.asarray(r_vals, dtype=float),
            "X": np.asarray(feats_list, dtype=float),
            "r0_norm": float(info["R0"]) / 6500.0,
            "t_rel_full": sub["t_rel"].to_numpy(dtype=float),
            "r_sm_full": sub["R_norm"].to_numpy(dtype=float),
            "b_sm_full": sub["B_norm"].to_numpy(dtype=float),
            "r_at_cut": float(sub.loc[int((sub["time_min"] - tr.cut_min).abs().idxmin()), "R_norm"]),
        }

    dec2_ids = [t.full_id for t in dec2]
    nov18_ids = [t.full_id for t in nov18]
    day1_ids = [t.full_id for t in dec2 if t.metadata["date"] == "2026-11-27"]
    day2_ids = [t.full_id for t in dec2 if t.metadata["date"] == "2026-12-01"]

    protos = {
        "LOO": [([x for j, x in enumerate(dec2_ids) if j != i], [dec2_ids[i]]) for i in range(len(dec2_ids))],
        "LODO": [(day1_ids, day2_ids), (day2_ids, day1_ids)],
        "INC": [(nov18_ids + [x for j, x in enumerate(dec2_ids) if j != i], [dec2_ids[i]]) for i in range(len(dec2_ids))],
        "TRF": [(nov18_ids, dec2_ids)],
    }

    knn_cache: dict = {}

    def run_algo(splits, algo: str) -> tuple[float, float, float]:
        sym_errs, pen_errs, h2_errs = [], [], []
        for tr_ids, tst_ids in splits:
            if algo == "limiar":
                r_th = float(np.mean([cache[i]["r_at_cut"] for i in tr_ids]))
                med_cut = float(np.median([cache[i]["cut_rel"] for i in tr_ids]))
                for tid in tst_ids:
                    e = cache[tid]
                    t_q, t_rel, rv, cut_log = e["t_q"], e["t_rel"], e["r_val"], e["cut_log"]
                    trig = rv >= r_th
                    ia = np.where(trig)[0]
                    ip = np.where(trig & (t_q <= cut_log + 1e-6))[0]
                    if len(ia):
                        err = float(t_q[ia[0]] - cut_log)
                    else:
                        err = float(e["t_plate"] + med_cut - cut_log)
                    sym_errs.append(err)
                    pen_errs.append(float(cut_log - t_q[ip[0]]) if len(ip) else 60.0)
                    h2_errs.append(abs(err))
                continue

            # Huber direct_cut (precisao ou seguro)
            if algo == "prec":
                f_idx, alpha, eps, w_knn, margin = FEATURE_SETS["compact_r_b_10"], 40.0, 1.35, 0.0, 0.70
            else:
                f_idx, alpha, eps, w_knn, margin = FEATURE_SETS["all_24"], 8.0, 1.2, 0.15, 0.70

            X_tr, y_tr, w_tr = [], [], []
            for tid in tr_ids:
                e = cache[tid]
                m = (e["t_rel"] >= 4.0) & (e["t_rel"] <= e["cut_rel"] + 1e-6)
                idxs = np.where(m)[0][::4]
                if len(idxs) == 0:
                    continue
                rem = np.maximum(0.0, e["cut_rel"] - e["t_rel"][idxs])
                X_tr.append(e["X"][idxs][:, f_idx])
                y_tr.append(np.full(len(idxs), e["cut_rel"], dtype=float))
                bw = 0.5 if e["campaign"] == "Nov18" else 1.0
                w_tr.append(bw * np.where(rem <= 10.0, 1.5, 1.0))

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = make_pipeline(StandardScaler(), HuberRegressor(alpha=alpha, epsilon=eps, max_iter=1000))
                model.fit(np.vstack(X_tr), np.concatenate(y_tr), huberregressor__sample_weight=np.concatenate(w_tr))

            tr_key = tuple(sorted(tr_ids))
            for tid in tst_ids:
                e = cache[tid]
                pred_rel = model.predict(e["X"][:, f_idx])
                if w_knn > 0.0:
                    k_key = (tr_key, tid)
                    if k_key not in knn_cache:
                        knn_cache[k_key] = knn_predict_series([cache[i] for i in tr_ids], e)
                    pred_rel = (1.0 - w_knn) * pred_rel + w_knn * knn_cache[k_key]

                pred_log = e["t_plate"] + pred_rel
                t_q, cut_log = e["t_q"], e["cut_log"]
                trig = (pred_log - margin) <= t_q
                ia = np.where(trig)[0]
                ip = np.where(trig & (t_q <= cut_log + 1e-6))[0]
                pre_m = t_q <= cut_log + 1e-6
                if len(ia):
                    err = float(t_q[ia[0]] - cut_log)
                else:
                    err = float(pred_log[pre_m][-1] - cut_log) if pre_m.any() else 60.0
                sym_errs.append(err)
                pen_errs.append(float(cut_log - t_q[ip[0]]) if len(ip) else 60.0)
                t_pre, p_pre = t_q[pre_m], pred_log[pre_m]
                i2 = int(np.argmin(np.abs(t_pre - (cut_log - 2.0))))
                h2_errs.append(abs(float(p_pre[i2] - cut_log)))

        return float(np.mean(np.abs(sym_errs))), float(np.mean(pen_errs)), float(np.mean(h2_errs))

    res = {
        "name": cfg.name,
        "despike": cfg.despike,
        "baseline": cfg.baseline,
        "norm_mode": cfg.norm_mode,
        "smoother": cfg.smoother,
        "cv_dec2_pct": cv_raw_dec2,
        "cv_nov18_pct": cv_raw_nov18,
    }
    for pname, splits in protos.items():
        for algo in ("limiar", "prec", "safe"):
            mae, pen, h2 = run_algo(splits, algo)
            res[f"{algo}_{pname}_mae"] = mae
            res[f"{algo}_{pname}_pen"] = pen
            res[f"{algo}_{pname}_h2"] = h2

    res["limiar_avg_mae"] = (res["limiar_LOO_mae"] + res["limiar_LODO_mae"] + res["limiar_INC_mae"] + res["limiar_TRF_mae"]) / 4.0
    res["prec_avg3_mae"] = (res["prec_LOO_mae"] + res["prec_LODO_mae"] + res["prec_INC_mae"]) / 3.0
    res["safe_avg4_pen"] = (res["safe_LOO_pen"] + res["safe_LODO_pen"] + res["safe_INC_pen"] + res["safe_TRF_pen"]) / 4.0
    res["safe_avg3_mae"] = (res["safe_LOO_mae"] + res["safe_LODO_mae"] + res["safe_INC_mae"]) / 3.0
    return res


def build_experiments() -> list[PrepConfig]:
    exps = [
        # Baseline atual
        PrepConfig("00_Baseline_Atual", "hampel", "0.15_0.75", "ratio", "sma_0.8"),
        # Eixo 1: Despike
        PrepConfig("01_Despike_None", "none", "0.15_0.75", "ratio", "sma_0.8"),
        PrepConfig("02_Despike_Median9", "median9", "0.15_0.75", "ratio", "sma_0.8"),
        PrepConfig("03_Despike_DiffClip", "diff_clip", "0.15_0.75", "ratio", "sma_0.8"),
        # Eixo 2: Baseline S0
        PrepConfig("04_Base_0.5_1.5", "hampel", "0.5_1.5", "ratio", "sma_0.8"),
        PrepConfig("05_Base_1.0_3.0", "hampel", "1.0_3.0", "ratio", "sma_0.8"),
        PrepConfig("06_Base_P10_0.2_3.0", "hampel", "p10_0.2_3.0", "ratio", "sma_0.8"),
        # Eixo 3: Correção / Normalização Óptica
        PrepConfig("07_Norm_DarkSubtract", "hampel", "0.15_0.75", "dark_subtract", "sma_0.8"),
        PrepConfig("08_Norm_LogBeerLambert", "hampel", "0.15_0.75", "log_ratio", "sma_0.8"),
        PrepConfig("09_Norm_DeltaAbs", "hampel", "0.15_0.75", "delta_abs", "sma_0.8"),
        PrepConfig("10_Norm_Chromatic", "hampel", "0.15_0.75", "chromatic", "sma_0.8"),
        # Eixo 4: Suavização / Filtro Causal
        PrepConfig("11_Smooth_None", "hampel", "0.15_0.75", "ratio", "none"),
        PrepConfig("12_Smooth_SMA_0.5", "hampel", "0.15_0.75", "ratio", "sma_0.5"),
        PrepConfig("13_Smooth_SMA_1.5", "hampel", "0.15_0.75", "ratio", "sma_1.5"),
        PrepConfig("14_Smooth_EMA_0.25", "hampel", "0.15_0.75", "ratio", "ema_0.25"),
        PrepConfig("15_Smooth_LocalLinear_1.0", "hampel", "0.15_0.75", "ratio", "local_linear_1.0"),
        PrepConfig("16_Smooth_RollMed_0.8", "hampel", "0.15_0.75", "ratio", "rmed_0.8"),
        # Eixo 5: Combinações físicas promissoras
        PrepConfig("17_Combo_Dark_Base1_3_LL1", "hampel", "1.0_3.0", "dark_subtract", "local_linear_1.0"),
        PrepConfig("18_Combo_Dark_P10_EMA", "hampel", "p10_0.2_3.0", "dark_subtract", "ema_0.25"),
        PrepConfig("19_Combo_Log_Base1_3_LL1", "hampel", "1.0_3.0", "log_ratio", "local_linear_1.0"),
        PrepConfig("20_Combo_Log_P10_SMA0.8", "hampel", "p10_0.2_3.0", "log_ratio", "sma_0.8"),
        PrepConfig("21_Combo_Med9_Base1_3_LL1", "median9", "1.0_3.0", "ratio", "local_linear_1.0"),
        PrepConfig("22_Combo_Dark_Med9_SMA0.8", "median9", "0.15_0.75", "dark_subtract", "sma_0.8"),
        PrepConfig("23_Combo_DeltaAbs_Base1_3_LL1", "hampel", "1.0_3.0", "delta_abs", "local_linear_1.0"),
        PrepConfig("24_Combo_Chromatic_Base1_3_EMA", "hampel", "1.0_3.0", "chromatic", "ema_0.25"),
    ]
    return exps


def plot_prep_comparison(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 9))

    # Painel 1: Impacto no Limiar Físico Puro (MAE médio 4 protocolos)
    s1 = df.sort_values("limiar_avg_mae")
    y1 = np.arange(len(s1))
    colors1 = ["#16a34a" if i < 3 else ("#dc2626" if n == "00_Baseline_Atual" else "#3b82f6") for i, n in enumerate(s1["name"])]
    axes[0].barh(y1, s1["limiar_avg_mae"], color=colors1, alpha=0.85)
    axes[0].set_yticks(y1)
    axes[0].set_yticklabels(s1["name"], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("MAE Médio 4 Protocolos (min)")
    axes[0].set_title("1. Limiar Físico Puro\n(LOO + LODO + INC + TRF)", fontsize=10.5, fontweight="bold")
    axes[0].grid(True, axis="x", alpha=0.3)

    # Painel 2: Impacto na Campeã de Precisão (MAE médio LOO+LODO+INC)
    s2 = df.sort_values("prec_avg3_mae")
    y2 = np.arange(len(s2))
    colors2 = ["#16a34a" if i < 3 else ("#dc2626" if n == "00_Baseline_Atual" else "#2563eb") for i, n in enumerate(s2["name"])]
    axes[1].barh(y2, s2["prec_avg3_mae"], color=colors2, alpha=0.85)
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(s2["name"], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("MAE Médio 3 Protocolos (min)")
    axes[1].set_title("2. Campeã Precisão (Huber 10f)\n(LOO + LODO + INC)", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, axis="x", alpha=0.3)

    # Painel 3: Impacto na Campeã Alarme Seguro (Erro Penalizado médio 4 protocolos)
    s3 = df.sort_values("safe_avg4_pen")
    y3 = np.arange(len(s3))
    colors3 = ["#16a34a" if i < 3 else ("#dc2626" if n == "00_Baseline_Atual" else "#7c3aed") for i, n in enumerate(s3["name"])]
    axes[2].barh(y3, s3["safe_avg4_pen"], color=colors3, alpha=0.85)
    axes[2].set_yticks(y3)
    axes[2].set_yticklabels(s3["name"], fontsize=8)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Erro Penalizado Médio 4 Protocolos (min)")
    axes[2].set_title("3. Campeã Alarme Seguro\n(LOO + LODO + INC + TRF)", fontsize=10.5, fontweight="bold")
    axes[2].grid(True, axis="x", alpha=0.3)

    fig.suptitle("Ablação de 25 Pipelines de Pré-processamento & Correção Causal (Verde = Top 3 | Vermelho = Baseline Atual)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_PREP.mkdir(parents=True, exist_ok=True)
    OUT_GRAFICOS.mkdir(parents=True, exist_ok=True)

    dec2 = load_dec2()
    nov18 = load_nov18()
    exps = build_experiments()

    print(f"Executando {len(exps)} pipelines de pré-processamento causal...", flush=True)
    rows = []
    for cfg in exps:
        r = evaluate_prep_config(cfg, nov18, dec2)
        rows.append(r)
        print(
            f"  {cfg.name:30s} | CV_Dec2={r['cv_dec2_pct']:4.2f}% | "
            f"Limiar4={r['limiar_avg_mae']:4.2f}m | "
            f"Prec3={r['prec_avg3_mae']:4.2f}m (LOO={r['prec_LOO_mae']:.2f} LODO={r['prec_LODO_mae']:.2f} INC={r['prec_INC_mae']:.2f}) | "
            f"SafePen4={r['safe_avg4_pen']:5.2f} (MAE3={r['safe_avg3_mae']:.2f}m)",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PREP / "preprocessing_ablation_results.csv", index=False)
    plot_prep_comparison(df, OUT_GRAFICOS / "comparacao_25_preprocessamentos_Dec2.png")

    print("\n=== TOP 5 PRÉ-PROCESSAMENTOS — Campeã Precisão (MAE médio LOO+LODO+INC) ===")
    cols = ["name", "cv_dec2_pct", "prec_LOO_mae", "prec_LODO_mae", "prec_INC_mae", "prec_avg3_mae", "limiar_avg_mae", "safe_avg4_pen"]
    print(df.sort_values("prec_avg3_mae").head(5)[cols].round(2).to_string(index=False))

    print("\n=== TOP 5 PRÉ-PROCESSAMENTOS — Limiar Físico Puro (MAE médio 4 protocolos) ===")
    print(df.sort_values("limiar_avg_mae").head(5)[cols].round(2).to_string(index=False))

    print("\n=== TOP 5 PRÉ-PROCESSAMENTOS — Campeã Alarme Seguro (Penalizado médio 4 protocolos) ===")
    print(df.sort_values("safe_avg4_pen").head(5)[cols].round(2).to_string(index=False))
    print(f"\nSalvo em {OUT_PREP} e {OUT_GRAFICOS / 'comparacao_25_preprocessamentos_Dec2.png'}")


if __name__ == "__main__":
    main()
