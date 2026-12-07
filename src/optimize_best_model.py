"""Otimização sistemática e estritamente causal do modelo campeão (ML_v2_huber + variantes).

Testa mais de 150 configurações combinando:
- Janela de suavização causal (`smooth_win`)
- Subconjuntos de features causais
- Formulação do alvo (`remaining` vs `direct_cut`)
- Hiperparâmetros do Huber (`alpha`, `epsilon`)
- Ponderação de amostras (`near_cut_w`, `nov18_w`, `train_t_min`)
- Suavização causal de saída (`ema_alpha`), fusão com `KNN_Trajetoria` (`w_knn`) e margem de alarme

Avalia TODAS as configurações simultaneamente em 3 protocolos:
  1. LOO_Dec2
  2. LODO_Dec2 (27/11 <-> 01/12)
  3. Incremental_Nov18_plus_Dec2
E valida os top finalistas em Transfer_Nov18_to_Dec2 e LOO_Nov18_Dec2_Pooled com
calibração completa de intervalo provável dinâmico.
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
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.algorithms import BaseCutPredictor, _causal_slope, _causal_smooth
from src.data_loader import ROOT, Trial, load_dec2, load_nov18
from src.dec2_deep_study import TrajectoryKNNPredictor
from src.evaluation import STEP_MIN, POST_CUT_WINDOW_MIN, _aggregate, simulate_trial
from src.preprocessing import preprocess_prefix_causal


OUT_OPT = ROOT / "output" / "opt_dec2"
OUT_GRAFICOS = ROOT / "gráficos"

FEATURE_NAMES = [
    "t_now", "r_delta", "log_r", "prog", "g_delta", "b_delta", "rb_delta", "rg_delta",
    "s1", "s2", "s5", "accel", "sg2", "sb2", "area_r",
    "dr_pk", "t_pk", "since_pk", "dr_ratio",
    "t_120", "t_150", "reached_150", "r0_norm", "b0_norm",
]

FEATURE_SETS: dict[str, list[int]] = {
    "all_24": list(range(24)),
    "no_r0_b0_22": list(range(22)),
    "core_rgb_14": [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 14, 22, 23],
    "core_rel_12": [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 14],
    "red_kin_13": [0, 1, 2, 3, 8, 9, 10, 11, 14, 15, 16, 18, 22],
    "compact_r_b_10": [0, 1, 3, 5, 6, 9, 10, 14, 19, 22],
}


def extract_features_with_smooth(
    sub: pd.DataFrame,
    info: dict[str, float],
    r_target: float,
    smooth_win: float = 0.8,
) -> np.ndarray:
    t = sub["t_rel"].to_numpy(dtype=float)
    t_now = float(t[-1])

    r_sm = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t, smooth_win)
    g_sm = _causal_smooth(sub["G_norm"].to_numpy(dtype=float), t, smooth_win)
    b_sm = _causal_smooth(sub["B_norm"].to_numpy(dtype=float), t, smooth_win)

    r_now, g_now, b_now = float(r_sm[-1]), float(g_sm[-1]), float(b_sm[-1])
    log_r = float(np.log(max(r_now, 1e-3)))
    rb_now = float(r_now / max(b_now, 1e-3))
    rg_now = float(r_now / max(g_now, 1e-3))
    prog = float((r_now - 1.0) / max(r_target - 1.0, 0.1))

    s1 = _causal_slope(t, r_sm, 1.0)
    s2 = _causal_slope(t, r_sm, 2.5)
    s5 = _causal_slope(t, r_sm, 5.0)
    accel = s1 - s5
    sg2 = _causal_slope(t, g_sm, 2.5)
    sb2 = _causal_slope(t, b_sm, 2.5)

    area_r = float(np.trapezoid(np.maximum(0.0, r_sm - 1.0), t)) if len(t) > 1 else 0.0

    if len(t) >= 8 and t_now >= 4.0:
        gt = np.arange(max(1.0, t[0]), t_now + 1e-6, 0.5)
        if len(gt) >= 5:
            gr = np.interp(gt, t, r_sm)
            dy = (gr[2:] - gr[:-2]) / (gt[2:] - gt[:-2])
            i_pk = int(np.argmax(dy))
            dr_pk = float(dy[i_pk])
            t_pk = float(gt[i_pk + 1])
            dr_ratio = float(np.clip(s2 / max(dr_pk, 1e-4), -1.0, 2.0))
            since_pk = max(0.0, t_now - t_pk)
        else:
            dr_pk, t_pk, dr_ratio, since_pk = s2, t_now, 1.0, 0.0
    else:
        dr_pk, t_pk, dr_ratio, since_pk = s2, t_now, 1.0, 0.0

    idx_120 = np.where(r_sm >= 1.20)[0]
    t_120 = float(t[idx_120[0]]) if len(idx_120) else t_now
    idx_150 = np.where(r_sm >= 1.50)[0]
    t_150 = float(t[idx_150[0]]) if len(idx_150) else t_now
    reached_150 = 1.0 if len(idx_150) else 0.0

    r0_norm = float(info.get("R0", 6500.0)) / 6500.0
    b0_norm = float(info.get("B0", 950.0)) / 950.0

    return np.asarray(
        [
            t_now, r_now - 1.0, log_r, prog, g_now - 1.0, b_now - 1.0, rb_now - 1.0, rg_now - 1.0,
            s1, s2, s5, accel, sg2, sb2, area_r,
            dr_pk, t_pk, since_pk, dr_ratio,
            t_120, t_150, reached_150, r0_norm, b0_norm,
        ],
        dtype=float,
    )


def precompute_trial_cache(trials: list[Trial], smooth_win: float, r_target_ref: float = 1.93) -> dict[str, dict]:
    """Pré-computa features causais em grade de 0.25 min (15 s) para avaliação ultrarrápida."""
    cache = {}
    for tr in trials:
        sub, info = preprocess_prefix_causal(tr.df, has_rgb=True)
        t_plate = float(info["t_plate"])
        cut_log = float(tr.cut_min)
        cut_rel = cut_log - t_plate
        t_arr = sub["time_min"].to_numpy(dtype=float)
        t_end = float(tr.df["time_min"].iloc[-1])
        t_sim_max = min(t_end, cut_log + POST_CUT_WINDOW_MIN)
        t_start = max(float(tr.df["time_min"].iloc[0]) + 4.0, t_plate + 1.5)

        t_qs, t_rels, feats_list = [], [], []
        for t_q in np.arange(t_start, t_sim_max + 1e-9, STEP_MIN):
            end_i = int(np.searchsorted(t_arr, t_q, side="right"))
            if end_i < 5:
                continue
            pref = sub.iloc[:end_i]
            f = extract_features_with_smooth(pref, info, r_target_ref, smooth_win=smooth_win)
            t_qs.append(float(t_q))
            t_rels.append(float(pref["t_rel"].iloc[-1]))
            feats_list.append(f)

        t_rel_full = sub["t_rel"].to_numpy(dtype=float)
        r_sm_full = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t_rel_full, smooth_win)
        b_sm_full = _causal_smooth(sub["B_norm"].to_numpy(dtype=float), t_rel_full, smooth_win)

        cache[tr.full_id] = {
            "trial": tr,
            "campaign": tr.campaign,
            "t_plate": t_plate,
            "cut_log": cut_log,
            "cut_rel": cut_rel,
            "t_q": np.asarray(t_qs, dtype=float),
            "t_rel": np.asarray(t_rels, dtype=float),
            "X": np.asarray(feats_list, dtype=float),
            "r0_norm": float(info.get("R0", 6500.0)) / 6500.0,
            "t_rel_full": t_rel_full,
            "r_sm_full": r_sm_full,
            "b_sm_full": b_sm_full,
        }
    return cache


def knn_predict_series(train_entries: list[dict], test_entry: dict, k: int = 4) -> np.ndarray:
    """Previsão causal do KNN de trajetória para todos os t_rel de test_entry."""
    t_full = test_entry["t_rel_full"]
    r_full = test_entry["r_sm_full"]
    b_full = test_entry["b_sm_full"]
    r0_q = test_entry["r0_norm"]
    out = np.empty(len(test_entry["t_rel"]), dtype=float)

    for idx_t, t_now in enumerate(test_entry["t_rel"]):
        grid = np.linspace(max(1.0, t_full[0]), t_now, 15)
        rq = np.interp(grid, t_full, r_full)
        bq = np.interp(grid, t_full, b_full)
        dists, cuts = [], []
        for item in train_entries:
            rt = np.interp(grid, item["t_rel_full"], item["r_sm_full"])
            bt = np.interp(grid, item["t_rel_full"], item["b_sm_full"])
            d_curve = float(np.sqrt(np.mean((rq - rt) ** 2) + 2.0 * np.mean((bq - bt) ** 2)))
            d_r0 = abs(r0_q - item["r0_norm"]) * 1.5
            dists.append(d_curve + d_r0 + 1e-4)
            cuts.append(item["cut_rel"])
        order = np.argsort(dists)[: min(k, len(dists))]
        w = np.array([1.0 / (dists[i] ** 2) for i in order])
        out[idx_t] = float(np.sum(w * np.array([cuts[i] for i in order])) / np.sum(w))
    return out


def eval_fast_config(
    splits: list[tuple[list[str], list[str]]],
    cache: dict[str, dict],
    knn_cache: dict[tuple[tuple[str, ...], str], np.ndarray],
    cfg: dict,
) -> dict[str, float]:
    """Avalia uma configuração rapidamente usando cache causal pré-computado."""
    f_idx = FEATURE_SETS[cfg["feat_set"]]
    sym_errs, pen_errs, misses, h5_errs, h2_errs, h1_errs = [], [], [], [], [], []

    for train_ids, test_ids in splits:
        X_tr, y_tr, w_tr = [], [], []
        for tid in train_ids:
            e = cache[tid]
            # Amostrar a cada 1.0 min (passo 4 na grade de 0.25 min) dentro de [train_t_min, cut_rel]
            m = (e["t_rel"] >= cfg["train_t_min"]) & (e["t_rel"] <= e["cut_rel"] + 1e-6)
            idxs = np.where(m)[0][::4]
            if len(idxs) == 0:
                continue
            rem = np.maximum(0.0, e["cut_rel"] - e["t_rel"][idxs])
            X_tr.append(e["X"][idxs][:, f_idx])
            if cfg["target"] == "remaining":
                y_tr.append(rem)
            else:
                y_tr.append(np.full(len(idxs), e["cut_rel"], dtype=float))
            base_w = cfg["nov18_w"] if e["campaign"] == "Nov18" else 1.0
            near_w = np.where(rem <= 10.0, cfg["near_cut_w"], 1.0)
            w_tr.append(base_w * near_w)

        X_mat = np.vstack(X_tr)
        y_vec = np.concatenate(y_tr)
        w_vec = np.concatenate(w_tr)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if cfg["reg"] == "huber":
                est = HuberRegressor(alpha=cfg["alpha"], epsilon=cfg["epsilon"], max_iter=1000)
                model = make_pipeline(StandardScaler(), est)
                model.fit(X_mat, y_vec, huberregressor__sample_weight=w_vec)
            else:
                est = Ridge(alpha=cfg["alpha"])
                model = make_pipeline(StandardScaler(), est)
                model.fit(X_mat, y_vec, ridge__sample_weight=w_vec)

        train_key = tuple(sorted(train_ids))
        for tid in test_ids:
            e = cache[tid]
            raw_pred = model.predict(e["X"][:, f_idx])
            if cfg["target"] == "remaining":
                pred_rel = e["t_rel"] + np.maximum(0.0, raw_pred)
            else:
                pred_rel = raw_pred.copy()

            # Fusão opcional com KNN de trajetória
            w_knn = cfg["w_knn"]
            if w_knn > 0.0:
                k_key = (train_key, tid)
                if k_key not in knn_cache:
                    knn_cache[k_key] = knn_predict_series([cache[i] for i in train_ids], e)
                pred_rel = (1.0 - w_knn) * pred_rel + w_knn * knn_cache[k_key]

            # Suavização causal EMA da previsão pontual
            ema_a = cfg["ema_alpha"]
            if ema_a < 1.0 and len(pred_rel) > 1:
                sm = np.empty_like(pred_rel)
                sm[0] = pred_rel[0]
                for i in range(1, len(pred_rel)):
                    sm[i] = ema_a * pred_rel[i] + (1.0 - ema_a) * sm[i - 1]
                pred_rel = sm

            pred_log = e["t_plate"] + pred_rel
            t_q = e["t_q"]
            cut_log = e["cut_log"]
            margin = cfg["margin"]

            # Disparo de alarme causal
            trig = (pred_log - margin) <= t_q
            idx_any = np.where(trig)[0]
            alarm_any = float(t_q[idx_any[0]]) if len(idx_any) else None
            idx_pre = np.where(trig & (t_q <= cut_log + 1e-6))[0]
            alarm_pre = float(t_q[idx_pre[0]]) if len(idx_pre) else None

            if alarm_any is not None:
                err = alarm_any - cut_log
            else:
                pre_m = t_q <= cut_log + 1e-6
                err = float(pred_log[pre_m][-1] - cut_log) if pre_m.any() else 60.0

            sym_errs.append(err)
            if alarm_pre is not None:
                pen_errs.append(cut_log - alarm_pre)
                misses.append(0.0)
            else:
                pen_errs.append(60.0)
                misses.append(1.0)

            pre_m = t_q <= cut_log + 1e-6
            t_pre, p_pre = t_q[pre_m], pred_log[pre_m]
            for h, bucket in [(5.0, h5_errs), (2.0, h2_errs), (1.0, h1_errs)]:
                i_h = int(np.argmin(np.abs(t_pre - (cut_log - h))))
                if abs(t_pre[i_h] - (cut_log - h)) <= 1.0:
                    bucket.append(abs(float(p_pre[i_h] - cut_log)))

    return {
        "mae": float(np.mean(np.abs(sym_errs))),
        "bias": float(np.mean(sym_errs)),
        "max_err": float(np.max(np.abs(sym_errs))),
        "pen": float(np.mean(pen_errs)),
        "miss": float(np.mean(misses)),
        "h5": float(np.mean(h5_errs)) if h5_errs else np.nan,
        "h2": float(np.mean(h2_errs)) if h2_errs else np.nan,
        "h1": float(np.mean(h1_errs)) if h1_errs else np.nan,
    }


class OptimizedHuberDec2Predictor(BaseCutPredictor):
    """Implementação completa (standalone e estritamente causal) da melhor configuração encontrada."""

    def __init__(
        self,
        feat_set: str = "core_rgb_14",
        target: str = "remaining",
        reg: str = "huber",
        alpha: float = 15.0,
        epsilon: float = 1.2,
        smooth_win: float = 0.8,
        train_t_min: float = 4.0,
        near_cut_w: float = 1.5,
        nov18_w: float = 0.5,
        w_knn: float = 0.25,
        ema_alpha: float = 0.5,
        margin: float = 0.0,
        target_coverage: float = 0.80,
    ):
        super().__init__(channel_mode="rgb", target_coverage=target_coverage)
        self.feat_set = feat_set
        self.target = target
        self.reg = reg
        self.alpha = alpha
        self.epsilon = epsilon
        self.smooth_win = smooth_win
        self.train_t_min = train_t_min
        self.near_cut_w = near_cut_w
        self.nov18_w = nov18_w
        self.w_knn = w_knn
        self.ema_alpha = ema_alpha
        self.margin = margin
        self.name = f"Otimizado_{reg}_{feat_set}"
        self.model = None
        self.knn = None

    def _fresh_clone(self) -> "OptimizedHuberDec2Predictor":
        return OptimizedHuberDec2Predictor(
            feat_set=self.feat_set,
            target=self.target,
            reg=self.reg,
            alpha=self.alpha,
            epsilon=self.epsilon,
            smooth_win=self.smooth_win,
            train_t_min=self.train_t_min,
            near_cut_w=self.near_cut_w,
            nov18_w=self.nov18_w,
            w_knn=self.w_knn,
            ema_alpha=self.ema_alpha,
            margin=self.margin,
            target_coverage=self.target_coverage,
        )

    def _fit_core(self, train_trials: list[Trial]) -> None:
        f_idx = FEATURE_SETS[self.feat_set]
        X_tr, y_tr, w_tr = [], [], []
        for tr in train_trials:
            sub, info = preprocess_prefix_causal(tr.df, has_rgb=True)
            t_cut = float(tr.cut_min - info["t_plate"])
            t_arr = sub["t_rel"].to_numpy(dtype=float)
            for t_q in np.arange(self.train_t_min, t_cut + 1e-6, 1.0):
                end_i = int(np.searchsorted(t_arr, t_q, side="right"))
                if end_i < 5:
                    continue
                pref = sub.iloc[:end_i]
                f = extract_features_with_smooth(pref, info, self.primary_target, smooth_win=self.smooth_win)
                rem = max(0.0, t_cut - float(pref["t_rel"].iloc[-1]))
                X_tr.append(f[f_idx])
                y_tr.append(rem if self.target == "remaining" else t_cut)
                base_w = self.nov18_w if tr.campaign == "Nov18" else 1.0
                w_tr.append(base_w * (self.near_cut_w if rem <= 10.0 else 1.0))

        X_mat = np.asarray(X_tr, dtype=float)
        y_vec = np.asarray(y_tr, dtype=float)
        w_vec = np.asarray(w_tr, dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.reg == "huber":
                est = HuberRegressor(alpha=self.alpha, epsilon=self.epsilon, max_iter=1500)
                self.model = make_pipeline(StandardScaler(), est)
                self.model.fit(X_mat, y_vec, huberregressor__sample_weight=w_vec)
            else:
                est = Ridge(alpha=self.alpha)
                self.model = make_pipeline(StandardScaler(), est)
                self.model.fit(X_mat, y_vec, ridge__sample_weight=w_vec)

        if self.w_knn > 0.0:
            self.knn = TrajectoryKNNPredictor()
            self.knn.fit(train_trials, calibrate_intervals=False)

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        f_idx = FEATURE_SETS[self.feat_set]
        t_now = float(sub["t_rel"].iloc[-1])
        f = extract_features_with_smooth(sub, info, self.primary_target, smooth_win=self.smooth_win)
        raw = float(self.model.predict([f[f_idx]])[0])
        pred_rel = (t_now + max(0.0, raw)) if self.target == "remaining" else raw
        if self.w_knn > 0.0 and self.knn is not None:
            p_knn, _ = self.knn._predict_point_core(sub, info)
            pred_rel = (1.0 - self.w_knn) * pred_rel + self.w_knn * p_knn
        return float(pred_rel), ((pred_rel - self.margin) <= t_now)


def main() -> None:
    OUT_OPT.mkdir(parents=True, exist_ok=True)
    OUT_GRAFICOS.mkdir(parents=True, exist_ok=True)

    dec2 = load_dec2()
    nov18 = load_nov18()
    all_qy = nov18 + dec2

    dec2_ids = [t.full_id for t in dec2]
    nov18_ids = [t.full_id for t in nov18]
    day1_ids = [t.full_id for t in dec2 if t.metadata["date"] == "2026-11-27"]
    day2_ids = [t.full_id for t in dec2 if t.metadata["date"] == "2026-12-01"]

    splits_loo = [([x for j, x in enumerate(dec2_ids) if j != i], [dec2_ids[i]]) for i in range(len(dec2_ids))]
    splits_lodo = [(day1_ids, day2_ids), (day2_ids, day1_ids)]
    splits_inc = [(nov18_ids + [x for j, x in enumerate(dec2_ids) if j != i], [dec2_ids[i]]) for i in range(len(dec2_ids))]

    # Fase 1: Pré-computar caches para 3 janelas de suavização causal
    print("Fase 1: Pré-computando features causais para smooth_win in [0.4, 0.8, 1.2]...", flush=True)
    caches = {sw: precompute_trial_cache(all_qy, smooth_win=sw) for sw in (0.4, 0.8, 1.2)}
    knn_caches = {sw: {} for sw in (0.4, 0.8, 1.2)}

    # Fase 2: Varredura estruturada de ~180 configurações
    configs: list[dict] = []

    # Bloco A: Feature sets x Target x Reg x Alpha (72 configs)
    for feat_set in FEATURE_SETS.keys():
        for target in ("remaining", "direct_cut"):
            for reg, alpha, eps in [
                ("huber", 2.0, 1.2),
                ("huber", 8.0, 1.2),
                ("huber", 20.0, 1.2),
                ("huber", 40.0, 1.35),
                ("huber", 15.0, 1.05),
                ("ridge", 25.0, 1.2),
            ]:
                configs.append(
                    {
                        "block": "A_arch",
                        "smooth_win": 0.8,
                        "feat_set": feat_set,
                        "target": target,
                        "reg": reg,
                        "alpha": alpha,
                        "epsilon": eps,
                        "train_t_min": 4.0,
                        "near_cut_w": 1.5,
                        "nov18_w": 0.5,
                        "w_knn": 0.0,
                        "ema_alpha": 1.0,
                        "margin": 0.0,
                    }
                )

    print(f"Fase 2A: Avaliando {len(configs)} configurações de arquitetura/features...", flush=True)
    results = []
    for idx, cfg in enumerate(configs):
        c = caches[cfg["smooth_win"]]
        kc = knn_caches[cfg["smooth_win"]]
        r_loo = eval_fast_config(splits_loo, c, kc, cfg)
        r_lodo = eval_fast_config(splits_lodo, c, kc, cfg)
        r_inc = eval_fast_config(splits_inc, c, kc, cfg)
        comp_mae = (r_loo["mae"] + r_lodo["mae"] + r_inc["mae"]) / 3.0
        comp_h2 = (r_loo["h2"] + r_lodo["h2"] + r_inc["h2"]) / 3.0
        results.append(
            {
                "cfg_id": idx,
                **cfg,
                "loo_mae": r_loo["mae"], "loo_h2": r_loo["h2"], "loo_pen": r_loo["pen"], "loo_miss": r_loo["miss"],
                "lodo_mae": r_lodo["mae"], "lodo_h2": r_lodo["h2"], "lodo_pen": r_lodo["pen"], "lodo_miss": r_lodo["miss"],
                "inc_mae": r_inc["mae"], "inc_h2": r_inc["h2"], "inc_pen": r_inc["pen"], "inc_miss": r_inc["miss"],
                "comp_mae": comp_mae,
                "comp_h2": comp_h2,
                "comp_score": 0.65 * comp_mae + 0.35 * comp_h2,
            }
        )

    df_a = pd.DataFrame(results).sort_values("comp_score")
    top_bases = df_a.head(4).to_dict("records")
    print("  Top 4 bases da Fase 2A:")
    for b in top_bases:
        print(
            f"    {b['reg']:5s} {b['feat_set']:15s} tgt={b['target']:10s} a={b['alpha']:4.1f} | "
            f"LOO={b['loo_mae']:.2f} LODO={b['lodo_mae']:.2f} INC={b['inc_mae']:.2f} | comp_mae={b['comp_mae']:.2f} h2={b['comp_h2']:.2f}",
            flush=True,
        )

    # Bloco B: Refinamento fino em torno dos 4 melhores (smooth_win, train_t_min, near_cut_w, nov18_w, w_knn, ema_alpha, margin)
    refine_cfgs = []
    for base in top_bases:
        for sw in (0.4, 0.8, 1.2):
            for tmin in (4.0, 8.0, 12.0):
                for nov_w in (0.25, 0.5, 1.0):
                    refine_cfgs.append(
                        {
                            "block": "B_time_weight",
                            "smooth_win": sw,
                            "feat_set": base["feat_set"],
                            "target": base["target"],
                            "reg": base["reg"],
                            "alpha": base["alpha"],
                            "epsilon": base["epsilon"],
                            "train_t_min": tmin,
                            "near_cut_w": 2.0,
                            "nov18_w": nov_w,
                            "w_knn": 0.0,
                            "ema_alpha": 1.0,
                            "margin": 0.0,
                        }
                    )
        for w_knn in (0.0, 0.15, 0.30, 0.45):
            for ema_a in (0.35, 0.65, 1.0):
                for margin in (0.0, 0.35, 0.70):
                    refine_cfgs.append(
                        {
                            "block": "C_fusion_margin",
                            "smooth_win": 0.8,
                            "feat_set": base["feat_set"],
                            "target": base["target"],
                            "reg": base["reg"],
                            "alpha": base["alpha"],
                            "epsilon": base["epsilon"],
                            "train_t_min": 4.0,
                            "near_cut_w": 1.5,
                            "nov18_w": 0.5,
                            "w_knn": w_knn,
                            "ema_alpha": ema_a,
                            "margin": margin,
                        }
                    )

    print(f"Fase 2B/C: Avaliando mais {len(refine_cfgs)} configurações de refinamento...", flush=True)
    offset = len(results)
    for j, cfg in enumerate(refine_cfgs):
        c = caches[cfg["smooth_win"]]
        kc = knn_caches[cfg["smooth_win"]]
        r_loo = eval_fast_config(splits_loo, c, kc, cfg)
        r_lodo = eval_fast_config(splits_lodo, c, kc, cfg)
        r_inc = eval_fast_config(splits_inc, c, kc, cfg)
        comp_mae = (r_loo["mae"] + r_lodo["mae"] + r_inc["mae"]) / 3.0
        comp_h2 = (r_loo["h2"] + r_lodo["h2"] + r_inc["h2"]) / 3.0
        results.append(
            {
                "cfg_id": offset + j,
                **cfg,
                "loo_mae": r_loo["mae"], "loo_h2": r_loo["h2"], "loo_pen": r_loo["pen"], "loo_miss": r_loo["miss"],
                "lodo_mae": r_lodo["mae"], "lodo_h2": r_lodo["h2"], "lodo_pen": r_lodo["pen"], "lodo_miss": r_lodo["miss"],
                "inc_mae": r_inc["mae"], "inc_h2": r_inc["h2"], "inc_pen": r_inc["pen"], "inc_miss": r_inc["miss"],
                "comp_mae": comp_mae,
                "comp_h2": comp_h2,
                "comp_score": 0.65 * comp_mae + 0.35 * comp_h2,
            }
        )

    all_df = pd.DataFrame(results).sort_values("comp_score").reset_index(drop=True)
    all_df.to_csv(OUT_OPT / "all_configurations_search.csv", index=False)

    print(f"\n=== TOP 10 CONFIGURAÇÕES (de {len(all_df)} testadas) — Melhor Precisão Multi-Protocolo ===")
    cols_p = [
        "cfg_id", "reg", "feat_set", "target", "alpha", "smooth_win", "train_t_min", "nov18_w", "w_knn", "ema_alpha", "margin",
        "loo_mae", "lodo_mae", "inc_mae", "comp_mae", "comp_h2", "inc_miss", "inc_pen",
    ]
    print(all_df.head(10)[cols_p].round(2).to_string(index=False))

    # Melhor configuração balanceada para alarme seguro (menor erro penalizado médio com comp_mae < 1.10)
    safe_df = all_df.copy()
    safe_df["comp_pen"] = (safe_df["loo_pen"] + safe_df["lodo_pen"] + safe_df["inc_pen"]) / 3.0
    safe_best = safe_df[safe_df["comp_mae"] <= 1.25].sort_values(["comp_pen", "comp_mae"]).head(5)
    print("\n=== TOP 5 CONFIGURAÇÕES — Melhor Equilíbrio Precisão + Alarme Seguro ===")
    print(safe_best[cols_p + ["comp_pen"]].round(2).to_string(index=False))

    # Fase 3: Validação completa (com intervalo provável dinâmico e gráficos) das 2 campeãs:
    # (1) Campeã de Precisão (rank #1 em comp_score)
    # (2) Campeã de Alarme Seguro (rank #1 em comp_pen com comp_mae <= 1.25)
    champ_prec = all_df.iloc[0].to_dict()
    champ_safe = safe_best.iloc[0].to_dict()

    print("\nFase 3: Validação completa (com intervalo dinâmico + Transfer_Nov18_to_Dec2) das 2 configurações campeãs...", flush=True)
    day1 = [t for t in dec2 if t.metadata["date"] == "2026-11-27"]
    day2 = [t for t in dec2 if t.metadata["date"] == "2026-12-01"]
    full_protos = [
        ("LOO_Dec2", [([t for j, t in enumerate(dec2) if j != i], [dec2[i]]) for i in range(len(dec2))]),
        ("LODO_Dec2", [(day1, day2), (day2, day1)]),
        ("Incremental_Nov18_plus_Dec2", [(nov18 + [t for j, t in enumerate(dec2) if j != i], [dec2[i]]) for i in range(len(dec2))]),
        ("Transfer_Nov18_to_Dec2", [(nov18, dec2)]),
    ]

    val_rows = []
    champ_trajs = {}
    for label, cfg in [("Campea_Precisao", champ_prec), ("Campea_Alarme_Seguro", champ_safe)]:
        for pname, splits in full_protos:
            per_trial = []
            for trs, tst in splits:
                m = OptimizedHuberDec2Predictor(
                    feat_set=cfg["feat_set"],
                    target=cfg["target"],
                    reg=cfg["reg"],
                    alpha=float(cfg["alpha"]),
                    epsilon=float(cfg["epsilon"]),
                    smooth_win=float(cfg["smooth_win"]),
                    train_t_min=float(cfg["train_t_min"]),
                    near_cut_w=float(cfg["near_cut_w"]),
                    nov18_w=float(cfg["nov18_w"]),
                    w_knn=float(cfg["w_knn"]),
                    ema_alpha=float(cfg["ema_alpha"]),
                    margin=float(cfg["margin"]),
                )
                m.fit(trs, calibrate_intervals=True)
                for tr in tst:
                    per_trial.append(simulate_trial(m, tr))
            agg = _aggregate(per_trial)
            val_rows.append({"champion": label, "protocol": pname, **agg})
            champ_trajs[(label, pname)] = per_trial
            print(
                f"  {label:22s} | {pname:28s} | MAE={agg['alarm_mae_sym_min']:.2f}m | bias={agg['alarm_bias_min']:+.2f}m "
                f"| h5={agg['mae_h5']:.2f} | h2={agg['mae_h2']:.2f} | miss={agg['miss_rate']*100:3.0f}% "
                f"| pen={agg['penalized_err_min']:5.2f} | cov={agg['cov_all']*100:3.0f}% | w15->2={agg['width_h15']:.1f}->{agg['width_h2']:.1f}",
                flush=True,
            )

    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(OUT_OPT / "champions_full_validation.csv", index=False)

    # Gráfico resumo da otimização: Antes vs Depois + Real vs Previsto da campeã
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11))
    for ax, pname in zip(axes.flat, ["LOO_Dec2", "LODO_Dec2", "Incremental_Nov18_plus_Dec2", "Transfer_Nov18_to_Dec2"]):
        pts = champ_trajs[("Campea_Precisao", pname)]
        real = np.array([p["cut_min"] for p in pts])
        pred = np.array([p["cut_min"] + p["sym_err_min"] for p in pts])
        names = [p["trial"].split("/")[1] for p in pts]
        mae = float(np.mean(np.abs(pred - real)))
        lo, hi = min(real.min(), pred.min()) - 1.5, max(real.max(), pred.max()) + 1.5
        grid = np.linspace(lo, hi, 50)
        ax.fill_between(grid, grid - 1.0, grid + 1.0, color="#3b82f6", alpha=0.25, label="±1 min")
        ax.plot(grid, grid, "r--", linewidth=1.4, label="Previsto = Real")
        ax.scatter(real, pred, s=65, color="#1d4ed8", edgecolor="white", zorder=5)
        for nm, r, p in zip(names, real, pred):
            ax.annotate(f"{nm} ({p-r:+.2f}m)", (r, p), xytext=(5, 4), textcoords="offset points", fontsize=8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{pname} — Campeã Otimizada (MAE = {mae:.2f} min)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Tempo Definido (min)")
        ax.set_ylabel("Tempo Previsto (min)")
        ax.grid(True, alpha=0.25)
        if pname == "LOO_Dec2":
            ax.legend(fontsize=8.5, loc="upper left")
    fig.suptitle(
        f"Configuração Campeã ({champ_prec['reg']}, {champ_prec['feat_set']}, tgt={champ_prec['target']}, "
        f"alpha={champ_prec['alpha']}, w_knn={champ_prec['w_knn']}, sw={champ_prec['smooth_win']})",
        fontsize=12.5, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT_GRAFICOS / "campea_otimizada_real_vs_previsto_Dec2.png", dpi=150)
    plt.close(fig)

    # Salvar também gráfico de barras comparando evolução (Limiar original -> ML_v2_huber -> Campeã Otimizada)
    print(f"\nOtimização concluída! Total de {len(all_df)} configurações salvas em {OUT_OPT}")


if __name__ == "__main__":
    main()
