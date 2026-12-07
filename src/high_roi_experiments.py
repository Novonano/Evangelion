"""Experimentos de alto retorno (esforço/ganho) para previsão causal do ponto de corte:

  1. Alinhamento causal pelo despertar da curva (`t_onset`: quando R/R0 cruza 1.05/1.08/1.12)
  2. Adaptação Online 1-Shot (1º ensaio do dia) e Sequencial Cronológica em Dec2
  3. Unificação com Base [0.5-1.5] + Log/LocalLinear + Sistema de 2 Estágios (Pré-Alerta + Corte)

Todas as operações são 100% estritamente causais (zero vazamento futuro).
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

from src.algorithms import BaseCutPredictor, CutForecast, ShrinkingIntervalCalibrator, _causal_slope
from src.data_loader import ROOT, Trial, load_dec2, load_nov18
from src.dec2_deep_study import TrajectoryKNNPredictor
from src.evaluation import POST_CUT_WINDOW_MIN, STEP_MIN, _aggregate
from src.optimize_best_model import FEATURE_SETS, extract_features_with_smooth
from src.preprocessing_lab import PrepConfig, preprocess_with_config


OUT_DIR = ROOT / "output" / "high_roi_experiments"
OUT_GRAFICOS = ROOT / "gráficos"

# Ordem cronológica real de execução em cada dia de Dec2 (da planilha DADOS DOS ENSAIOS)
DEC2_DAY1_ORDER = ["log16", "log17", "log18", "log19"]  # 2026-11-27
DEC2_DAY2_ORDER = ["log22", "log20", "log21", "log23"]  # 2026-12-01


@dataclass
class TwoStageForecast(CutForecast):
    pre_alert_triggered: bool = False
    stage: str = "AGUARDANDO"  # AGUARDANDO | PRE_ALERTA | CORTE


def detect_onset_causal(
    sub: pd.DataFrame,
    onset_thresh: float = 1.08,
    min_t_rel: float = 1.5,
    sustain: int = 5,
) -> tuple[bool, float]:
    """Detecta causalmente o instante `t_onset` em que R_norm desperta acima de `onset_thresh`."""
    t = sub["t_rel"].to_numpy(dtype=float)
    r = sub["R_norm"].to_numpy(dtype=float)
    mask = t >= min_t_rel
    if not mask.any():
        return False, float(t[-1]) if len(t) else 0.0
    t_m = t[mask]
    r_m = r[mask]
    above = r_m >= onset_thresh
    if not above.any():
        return False, float(t[-1])
    # Sustentado por `sustain` amostras consecutivas
    count = 0
    for i, flag in enumerate(above):
        if flag:
            count += 1
            if count >= sustain:
                return True, float(t_m[i - sustain + 1])
        else:
            count = 0
    return False, float(t[-1])


class UnifiedCoagulationPredictor(BaseCutPredictor):
    """Modelo unificado causal integrando:
      - Pré-processamento vencedor (`PrepConfig`, padrão `Base [0.5-1.5]`)
      - Alinhamento opcional por `t_onset` (`use_onset=True`)
      - Huber direct_cut + fusão opcional com KNN de trajetória e Limiar LocalLinear
      - Adaptação online opcional por offset aditivo (`bias_offset`) e limiar `R_corte`
      - Saída de 2 estágios (Pré-Alerta + Corte) com intervalo provável que encolhe
    """

    def __init__(
        self,
        prep_cfg: PrepConfig | None = None,
        feat_set: str = "compact_r_b_10",
        alpha: float = 40.0,
        epsilon: float = 1.35,
        w_knn: float = 0.0,
        w_phys: float = 0.0,
        nov18_w: float = 0.5,
        margin: float = 0.70,
        use_onset: bool = False,
        onset_thresh: float = 1.08,
        bias_offset: float = 0.0,
        r_thresh_override: float | None = None,
        pre_alert_lead_min: float = 2.5,
        target_coverage: float = 0.80,
        label: str = "Unified",
    ):
        super().__init__(channel_mode="rgb", target_coverage=target_coverage)
        self.prep_cfg = prep_cfg or PrepConfig("Base0.5_1.5_SMA0.8", "hampel", "0.5_1.5", "ratio", "sma_0.8")
        self.phys_cfg = PrepConfig("Base0.5_1.5_LocalLin1.0", "hampel", "0.5_1.5", "ratio", "local_linear_1.0")
        self.feat_set = feat_set
        self.alpha = alpha
        self.epsilon = epsilon
        self.w_knn = w_knn
        self.w_phys = w_phys
        self.nov18_w = nov18_w
        self.margin = margin
        self.use_onset = use_onset
        self.onset_thresh = onset_thresh
        self.bias_offset = bias_offset
        self.r_thresh_override = r_thresh_override
        self.pre_alert_lead_min = pre_alert_lead_min
        self.name = label
        self.model = None
        self.knn = None
        self.r_phys_thresh = 1.92
        self.median_post_onset = 20.0
        self.median_slope_phys = 0.045

    def _fresh_clone(self) -> "UnifiedCoagulationPredictor":
        return UnifiedCoagulationPredictor(
            prep_cfg=self.prep_cfg,
            feat_set=self.feat_set,
            alpha=self.alpha,
            epsilon=self.epsilon,
            w_knn=self.w_knn,
            w_phys=self.w_phys,
            nov18_w=self.nov18_w,
            margin=self.margin,
            use_onset=self.use_onset,
            onset_thresh=self.onset_thresh,
            bias_offset=self.bias_offset,
            r_thresh_override=self.r_thresh_override,
            pre_alert_lead_min=self.pre_alert_lead_min,
            target_coverage=self.target_coverage,
            label=self.name,
        )

    def _make_feature_vec(self, sub: pd.DataFrame, info: dict[str, float]) -> np.ndarray:
        f_idx = FEATURE_SETS[self.feat_set]
        base = extract_features_with_smooth(sub, info, self.primary_target, smooth_win=0.05)[f_idx]
        if not self.use_onset:
            return base
        t_now = float(sub["t_rel"].iloc[-1])
        found, t_on = detect_onset_causal(sub, onset_thresh=self.onset_thresh)
        t_since = max(0.0, t_now - t_on) if found else 0.0
        extra = np.asarray([1.0 if found else 0.0, t_on if found else t_now, t_since], dtype=float)
        return np.concatenate([base, extra])

    def _fit_core(self, train_trials: list[Trial]) -> None:
        X_tr, y_tr, w_tr = [], [], []
        post_onsets, r_phys_cuts, phys_slopes = [], [], []

        for tr in train_trials:
            sub, info = preprocess_with_config(tr.df, self.prep_cfg)
            t_cut = float(tr.cut_min - info["t_plate"])
            t_arr = sub["t_rel"].to_numpy(dtype=float)

            # Estatísticas para onset
            found_full, t_on_full = detect_onset_causal(sub.loc[t_arr <= t_cut], onset_thresh=self.onset_thresh)
            if found_full and t_cut > t_on_full:
                post_onsets.append(t_cut - t_on_full)

            # Estatísticas para braço físico LocalLinear
            sub_p, info_p = preprocess_with_config(tr.df, self.phys_cfg)
            idx_c = int((sub_p["time_min"] - tr.cut_min).abs().idxmin())
            r_phys_cuts.append(float(sub_p.loc[idx_c, "R_norm"]))
            t_p = sub_p["t_rel"].to_numpy(dtype=float)
            m_sl = (t_p >= t_cut - 6.0) & (t_p <= t_cut)
            if m_sl.sum() >= 5:
                sl = _causal_slope(t_p[m_sl], sub_p.loc[m_sl, "R_norm"].to_numpy(dtype=float), 6.0)
                if sl > 0.005:
                    phys_slopes.append(sl)

            for t_q in np.arange(4.0, t_cut + 1e-6, 1.0):
                end_i = int(np.searchsorted(t_arr, t_q, side="right"))
                if end_i < 5:
                    continue
                pref = sub.iloc[:end_i]
                f = self._make_feature_vec(pref, info)
                rem = max(0.0, t_cut - float(pref["t_rel"].iloc[-1]))

                if self.use_onset:
                    found_p, t_on_p = detect_onset_causal(pref, onset_thresh=self.onset_thresh)
                    # Alvo: duração pós-despertar (quando já despertou) ou tempo total relativo
                    target_val = (t_cut - t_on_p) if found_p else t_cut
                else:
                    target_val = t_cut

                X_tr.append(f)
                y_tr.append(target_val)
                base_w = self.nov18_w if tr.campaign == "Nov18" else 1.0
                if tr.metadata.get("is_day_calib", False):
                    base_w = float(tr.metadata.get("calib_weight", 2.0))
                w_tr.append(base_w * (1.5 if rem <= 10.0 else 1.0))

        self.r_phys_thresh = float(self.r_thresh_override) if self.r_thresh_override is not None else float(np.mean(r_phys_cuts))
        if post_onsets:
            self.median_post_onset = float(np.median(post_onsets))
        if phys_slopes:
            self.median_slope_phys = float(np.median(phys_slopes))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = make_pipeline(
                StandardScaler(),
                HuberRegressor(alpha=self.alpha, epsilon=self.epsilon, max_iter=1500),
            )
            self.model.fit(
                np.asarray(X_tr, dtype=float),
                np.asarray(y_tr, dtype=float),
                huberregressor__sample_weight=np.asarray(w_tr, dtype=float),
            )

        if self.w_knn > 0.0:
            self.knn = TrajectoryKNNPredictor()
            self.knn.fit(train_trials, calibrate_intervals=False)

    def _compute_training_stats(self, train_trials: list[Trial]) -> None:
        cuts_rel, p_cuts = [], []
        for tr in train_trials:
            sub, info = preprocess_with_config(tr.df, self.prep_cfg)
            cuts_rel.append(float(tr.cut_min - info["t_plate"]))
            idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            p_cuts.append(float(sub.loc[idx, "R_norm"]))
        self.median_cut_rel = float(np.median(cuts_rel)) if cuts_rel else 27.0
        self.primary_target = float(np.median(p_cuts)) if p_cuts else 1.92
        self.primary_sign = 1.0

    def _predict_phys_rel(self, sub_p: pd.DataFrame) -> tuple[float, bool]:
        t = sub_p["t_rel"].to_numpy(dtype=float)
        r = sub_p["R_norm"].to_numpy(dtype=float)
        t_now = float(t[-1])
        r_now = float(r[-1])
        if r_now >= self.r_phys_thresh:
            return t_now, True
        sl = _causal_slope(t, r, 2.5)
        if r_now >= 1.25 and sl > 0.012:
            rem = float(np.clip((self.r_phys_thresh - r_now) / sl, 0.0, 20.0))
            return t_now + rem, False
        return max(t_now + 0.5, self.median_cut_rel), False

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t_now = float(sub["t_rel"].iloc[-1])
        f = self._make_feature_vec(sub, info)
        raw = float(self.model.predict([f])[0])
        if self.use_onset:
            found, t_on = detect_onset_causal(sub, onset_thresh=self.onset_thresh)
            pred_ml = (t_on + raw) if found else raw
        else:
            pred_ml = raw

        pred_rel = pred_ml
        if self.w_knn > 0.0 and self.knn is not None:
            p_knn, _ = self.knn._predict_point_core(sub, info)
            pred_rel = (1.0 - self.w_knn) * pred_rel + self.w_knn * p_knn

        if self.w_phys > 0.0:
            p_phys, alarm_p = self._predict_phys_rel(sub)
            # Se usarmos w_phys = 1.0, é o modelo físico puro
            pred_rel = (1.0 - self.w_phys) * pred_rel + self.w_phys * p_phys
            if self.w_phys >= 0.99 and alarm_p:
                return t_now, True

        pred_rel = pred_rel - self.bias_offset
        return float(pred_rel), ((pred_rel - self.margin) <= t_now)

    def predict_two_stage(self, sub: pd.DataFrame, info: dict[str, float]) -> TwoStageForecast:
        fc = self.predict_preprocessed(sub, info)
        pre_alert = (fc.low_min <= fc.t_now + self.pre_alert_lead_min) or (fc.point_min <= fc.t_now + 3.0) or fc.alarm_triggered
        if fc.alarm_triggered:
            stage = "CORTE"
        elif pre_alert:
            stage = "PRE_ALERTA"
        else:
            stage = "AGUARDANDO"
        return TwoStageForecast(
            t_now=fc.t_now,
            t_rel_now=fc.t_rel_now,
            point_min=fc.point_min,
            low_min=fc.low_min,
            high_min=fc.high_min,
            alarm_triggered=fc.alarm_triggered,
            pre_alert_triggered=bool(pre_alert),
            stage=stage,
        )

    def predict_prefix_two_stage(self, prefix: pd.DataFrame) -> TwoStageForecast:
        sub, info = preprocess_with_config(prefix, self.prep_cfg)
        return self.predict_two_stage(sub, info)


def simulate_unified_trial(model: UnifiedCoagulationPredictor, trial: Trial) -> dict:
    """Simula execução causal do sistema de 2 estágios (Pré-Alerta + Corte) a cada 15 s."""
    df = trial.df
    cut = float(trial.cut_min)
    t_end = float(df["time_min"].iloc[-1])
    t_sim_max = min(t_end, cut + POST_CUT_WINDOW_MIN)

    sub_full, info_full = preprocess_with_config(df, model.prep_cfg)
    t_plate = float(info_full["t_plate"])
    t_start = max(float(df["time_min"].iloc[0]) + 4.0, t_plate + 3.0)
    t_arr = sub_full["time_min"].to_numpy(dtype=float)

    forecasts: list[TwoStageForecast] = []
    pre_alert_min: float | None = None
    alarm_before_cut: float | None = None
    alarm_any: float | None = None

    for t_q in np.arange(t_start, t_sim_max + 1e-9, STEP_MIN):
        end_i = int(np.searchsorted(t_arr, t_q, side="right"))
        if end_i < 5:
            continue
        fc = model.predict_two_stage(sub_full.iloc[:end_i], info_full)
        forecasts.append(fc)
        if pre_alert_min is None and fc.pre_alert_triggered:
            pre_alert_min = float(t_q)
        if alarm_any is None and fc.alarm_triggered:
            alarm_any = float(t_q)
        if alarm_before_cut is None and fc.alarm_triggered and t_q <= cut + 1e-6:
            alarm_before_cut = float(t_q)

    if alarm_any is not None:
        sym_err = alarm_any - cut
    else:
        at_cut = [f for f in forecasts if f.t_now <= cut + 1e-6]
        sym_err = (at_cut[-1].point_min - cut) if at_cut else 60.0

    pen_err = (cut - alarm_before_cut) if alarm_before_cut is not None else 60.0
    pre_lead = (cut - pre_alert_min) if (pre_alert_min is not None and pre_alert_min <= cut + 1e-6) else np.nan
    pre_ok = bool(pre_alert_min is not None and 0.5 <= (cut - pre_alert_min) <= 10.0)

    pre_cut = [f for f in forecasts if f.t_now <= cut + 1e-6]
    cov_all = float(np.mean([f.low_min <= cut <= f.high_min for f in pre_cut])) if pre_cut else np.nan
    h_metrics = {}
    for h in (15.0, 5.0, 2.0):
        if pre_cut:
            nearest = min(pre_cut, key=lambda f: abs(f.t_now - (cut - h)))
            if abs(nearest.t_now - (cut - h)) <= 1.0:
                h_metrics[f"mae_h{int(h)}"] = abs(nearest.point_min - cut)
                h_metrics[f"width_h{int(h)}"] = nearest.high_min - nearest.low_min

    return {
        "trial": trial.full_id,
        "cut_min": cut,
        "pre_alert_min": pre_alert_min,
        "pre_alert_lead_min": pre_lead,
        "pre_alert_ok": pre_ok,
        "alarm_any_min": alarm_any,
        "sym_err_min": sym_err,
        "sym_abs_err_min": abs(sym_err),
        "penalized_err_min": pen_err,
        "missed_before_cut": alarm_before_cut is None,
        "within_1m": abs(sym_err) <= 1.0,
        "within_1.5m": abs(sym_err) <= 1.5,
        "cov_all": cov_all,
        "forecasts": forecasts,
        **h_metrics,
    }


def summarize_results(per_trial: list[dict]) -> dict:
    return {
        "n": len(per_trial),
        "mae": float(np.mean([r["sym_abs_err_min"] for r in per_trial])),
        "bias": float(np.mean([r["sym_err_min"] for r in per_trial])),
        "max_err": float(np.max([r["sym_abs_err_min"] for r in per_trial])),
        "within_1m_pct": float(np.mean([r["within_1m"] for r in per_trial]) * 100.0),
        "within_1.5m_pct": float(np.mean([r["within_1.5m"] for r in per_trial]) * 100.0),
        "miss_pct": float(np.mean([r["missed_before_cut"] for r in per_trial]) * 100.0),
        "pen": float(np.mean([r["penalized_err_min"] for r in per_trial])),
        "h5": float(np.nanmean([r.get("mae_h5", np.nan) for r in per_trial])),
        "h2": float(np.nanmean([r.get("mae_h2", np.nan) for r in per_trial])),
        "cov_pct": float(np.nanmean([r["cov_all"] for r in per_trial]) * 100.0),
        "w15": float(np.nanmean([r.get("width_h15", np.nan) for r in per_trial])),
        "w2": float(np.nanmean([r.get("width_h2", np.nan) for r in per_trial])),
        "pre_ok_pct": float(np.mean([r["pre_alert_ok"] for r in per_trial]) * 100.0),
        "pre_lead_min": float(np.nanmean([r["pre_alert_lead_min"] for r in per_trial])),
    }


def run_experiment_1_onset(nov18: list[Trial], dec2: list[Trial]) -> pd.DataFrame:
    """Experimento 1: Alinhamento causal pelo despertar da curva (`t_onset`)."""
    print("\n================ EXPERIMENTO 1: ALINHAMENTO CAUSAL POR t_onset ================", flush=True)
    day1 = [t for t in dec2 if t.metadata["date"] == "2026-11-27"]
    day2 = [t for t in dec2 if t.metadata["date"] == "2026-12-01"]
    pooled = nov18 + dec2

    protocols = [
        ("LOO_Nov18_9", [([t for j, t in enumerate(nov18) if j != i], [nov18[i]]) for i in range(len(nov18))]),
        ("LOO_Nov18_Dec2_Pooled", [([t for j, t in enumerate(pooled) if j != i], [pooled[i]]) for i in range(len(pooled))]),
        ("Transfer_Nov18_to_Dec2", [(nov18, dec2)]),
        ("LOO_Dec2", [([t for j, t in enumerate(dec2) if j != i], [dec2[i]]) for i in range(len(dec2))]),
        ("LODO_Dec2", [(day1, day2), (day2, day1)]),
    ]

    variants = [
        ("Sem_Onset_Base0.5_1.5", dict(use_onset=False, feat_set="compact_r_b_10", alpha=40.0, epsilon=1.35, margin=0.70)),
        ("Onset_1.05_Compact", dict(use_onset=True, onset_thresh=1.05, feat_set="compact_r_b_10", alpha=40.0, epsilon=1.35, margin=0.70)),
        ("Onset_1.08_Compact", dict(use_onset=True, onset_thresh=1.08, feat_set="compact_r_b_10", alpha=40.0, epsilon=1.35, margin=0.70)),
        ("Onset_1.12_Compact", dict(use_onset=True, onset_thresh=1.12, feat_set="compact_r_b_10", alpha=40.0, epsilon=1.35, margin=0.70)),
        ("Sem_Onset_Safe_All24", dict(use_onset=False, feat_set="all_24", alpha=8.0, epsilon=1.2, w_knn=0.15, margin=0.70)),
        ("Onset_1.08_Safe_All24", dict(use_onset=True, onset_thresh=1.08, feat_set="all_24", alpha=8.0, epsilon=1.2, w_knn=0.15, margin=0.70)),
    ]

    rows = []
    for pname, splits in protocols:
        for vname, kwargs in variants:
            pts = []
            for trs, tst in splits:
                m = UnifiedCoagulationPredictor(label=vname, **kwargs)
                m.fit(trs, calibrate_intervals=False)
                for tr in tst:
                    pts.append(simulate_unified_trial(m, tr))
            s = summarize_results(pts)
            rows.append({"protocol": pname, "variant": vname, **s})
            print(
                f"  {pname:23s} | {vname:22s} | MAE={s['mae']:4.2f}m | bias={s['bias']:+5.2f}m "
                f"| h2={s['h2']:4.2f}m | <=1m={s['within_1m_pct']:3.0f}% | miss={s['miss_pct']:3.0f}% | pen={s['pen']:5.2f}",
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp1_onset_alignment.csv", index=False)
    return df


def _clone_trial_with_weight(tr: Trial, weight: float) -> Trial:
    meta = dict(tr.metadata)
    meta["is_day_calib"] = True
    meta["calib_weight"] = weight
    return Trial(
        campaign=tr.campaign,
        trial_id=tr.trial_id,
        df=tr.df,
        cut_min=tr.cut_min,
        cut_source=tr.cut_source,
        has_rgb=tr.has_rgb,
        temperature_c=tr.temperature_c,
        metadata=meta,
    )


def run_experiment_2_online_adaptation(nov18: list[Trial], dec2: list[Trial]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experimento 2: Adaptação Online 1-Shot (1º ensaio do dia) e Sequencial Cronológica."""
    print("\n================ EXPERIMENTO 2: ADAPTAÇÃO ONLINE 1-SHOT & SEQUENCIAL ================", flush=True)
    by_id = {t.trial_id: t for t in dec2}
    day1_seq = [by_id[k] for k in DEC2_DAY1_ORDER]  # log16 -> log17 -> log18 -> log19
    day2_seq = [by_id[k] for k in DEC2_DAY2_ORDER]  # log22 -> log20 -> log21 -> log23
    full_chrono = day1_seq + day2_seq

    prep_std = PrepConfig("Base0.5_1.5_SMA0.8", "hampel", "0.5_1.5", "ratio", "sma_0.8")
    prep_ll = PrepConfig("Base0.5_1.5_LocalLin1.0", "hampel", "0.5_1.5", "ratio", "local_linear_1.0")

    strategies = [
        "0_Sem_Adaptacao_HuberSafe",
        "1_Sem_Adaptacao_LimiarLocalLin",
        "2_Offset_Aditivo_0.75_HuberSafe",
        "3_Retreino_Peso2_HuberPrec",
        "4_Retreino_Peso2_HuberSafe",
        "5_Limiar_LocalLin_EMA_0.6",
        "6_Consenso_Huber_LocalLin_Adapt",
    ]

    summary_rows, per_trial_rows = [], []

    def eval_strategy(regime: str, strat: str) -> list[dict]:
        pts = []
        if regime == "1Shot_Por_Dia":
            # Treina em Nov18, usa apenas o 1º ensaio de cada dia para adaptar, testa nos outros 3 de cada dia (6 testes)
            day_groups = [(day1_seq[0], day1_seq[1:]), (day2_seq[0], day2_seq[1:])]
            for cal_tr, test_list in day_groups:
                model = _build_adapted_model(strat, nov18, [cal_tr], prep_std, prep_ll)
                for tr in test_list:
                    r = simulate_unified_trial(model, tr)
                    pts.append(r)
        elif regime == "Sequencial_Cronologico":
            # Previsão em ordem cronológica estrita: cada ensaio só entra no histórico DEPOIS de testado!
            seen: list[Trial] = []
            for tr in full_chrono:
                model = _build_adapted_model(strat, nov18, seen, prep_std, prep_ll)
                r = simulate_unified_trial(model, tr)
                pts.append(r)
                seen.append(tr)
        return pts

    def _build_adapted_model(strat: str, base_trs: list[Trial], day_trs: list[Trial], prep_std: PrepConfig, prep_ll: PrepConfig) -> UnifiedCoagulationPredictor:
        if strat == "0_Sem_Adaptacao_HuberSafe":
            m = UnifiedCoagulationPredictor(prep_cfg=prep_std, feat_set="all_24", alpha=8.0, epsilon=1.2, w_knn=0.15, margin=0.70, label=strat)
            m.fit(base_trs, calibrate_intervals=False)
            return m

        if strat == "1_Sem_Adaptacao_LimiarLocalLin":
            m = UnifiedCoagulationPredictor(prep_cfg=prep_ll, feat_set="compact_r_b_10", w_phys=1.0, margin=0.0, label=strat)
            m.fit(base_trs, calibrate_intervals=False)
            return m

        if strat == "2_Offset_Aditivo_0.75_HuberSafe":
            base_m = UnifiedCoagulationPredictor(prep_cfg=prep_std, feat_set="all_24", alpha=8.0, epsilon=1.2, w_knn=0.15, margin=0.70, label=strat)
            base_m.fit(base_trs, calibrate_intervals=False)
            if day_trs:
                errs = [simulate_unified_trial(base_m, tr)["sym_err_min"] for tr in day_trs]
                base_m.bias_offset = 0.75 * float(np.mean(errs))
            return base_m

        if strat == "3_Retreino_Peso2_HuberPrec":
            aug = list(base_trs) + [_clone_trial_with_weight(t, 2.0) for t in day_trs]
            m = UnifiedCoagulationPredictor(prep_cfg=prep_std, feat_set="compact_r_b_10", alpha=40.0, epsilon=1.35, w_knn=0.0, margin=0.70, label=strat)
            m.fit(aug, calibrate_intervals=False)
            return m

        if strat == "4_Retreino_Peso2_HuberSafe":
            aug = list(base_trs) + [_clone_trial_with_weight(t, 2.0) for t in day_trs]
            m = UnifiedCoagulationPredictor(prep_cfg=prep_std, feat_set="all_24", alpha=8.0, epsilon=1.2, w_knn=0.15, margin=0.70, label=strat)
            m.fit(aug, calibrate_intervals=False)
            return m

        if strat == "5_Limiar_LocalLin_EMA_0.6":
            m = UnifiedCoagulationPredictor(prep_cfg=prep_ll, feat_set="compact_r_b_10", w_phys=1.0, margin=0.0, label=strat)
            m.fit(base_trs, calibrate_intervals=False)
            r_curr = m.r_phys_thresh
            for tr in day_trs:
                sub, _ = preprocess_with_config(tr.df, prep_ll)
                idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
                r_obs = float(sub.loc[idx, "R_norm"])
                r_curr = 0.4 * r_curr + 0.6 * r_obs
            m.r_phys_thresh = r_curr
            return m

        if strat == "6_Consenso_Huber_LocalLin_Adapt":
            aug = list(base_trs) + [_clone_trial_with_weight(t, 2.0) for t in day_trs]
            m = UnifiedCoagulationPredictor(prep_cfg=prep_ll, feat_set="compact_r_b_10", alpha=40.0, epsilon=1.35, w_phys=0.35, margin=0.50, label=strat)
            m.fit(aug, calibrate_intervals=False)
            if day_trs:
                r_curr = m.r_phys_thresh
                for tr in day_trs:
                    sub, _ = preprocess_with_config(tr.df, prep_ll)
                    idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
                    r_curr = 0.5 * r_curr + 0.5 * float(sub.loc[idx, "R_norm"])
                m.r_phys_thresh = r_curr
            return m
        raise ValueError(strat)

    for regime in ("1Shot_Por_Dia", "Sequencial_Cronologico"):
        print(f"\n  --- Regime: {regime} ---", flush=True)
        for strat in strategies:
            pts = eval_strategy(regime, strat)
            s = summarize_results(pts)
            summary_rows.append({"regime": regime, "strategy": strat, **s})
            for idx_order, r in enumerate(pts, start=1):
                per_trial_rows.append(
                    {
                        "regime": regime,
                        "strategy": strat,
                        "step": idx_order,
                        "trial": r["trial"],
                        "cut_min": r["cut_min"],
                        "sym_err_min": r["sym_err_min"],
                        "sym_abs_err_min": r["sym_abs_err_min"],
                        "missed_before_cut": r["missed_before_cut"],
                    }
                )
            print(
                f"    {strat:34s} | MAE={s['mae']:4.2f}m | bias={s['bias']:+5.2f}m | <=1m={s['within_1m_pct']:3.0f}% "
                f"| <=1.5m={s['within_1.5m_pct']:3.0f}% | miss={s['miss_pct']:3.0f}% | pen={s['pen']:5.2f}",
                flush=True,
            )

    sum_df = pd.DataFrame(summary_rows)
    pt_df = pd.DataFrame(per_trial_rows)
    sum_df.to_csv(OUT_DIR / "exp2_online_adaptation_summary.csv", index=False)
    pt_df.to_csv(OUT_DIR / "exp2_online_adaptation_per_trial.csv", index=False)
    return sum_df, pt_df


def run_experiment_3_two_stage_unified(nov18: list[Trial], dec2: list[Trial]) -> tuple[pd.DataFrame, dict]:
    """Experimento 3: Sistema Unificado (Base [0.5-1.5] + Log/LocalLinear) com 2 Estágios (Pré-Alerta + Corte)."""
    print("\n================ EXPERIMENTO 3: SISTEMA UNIFICADO 2 ESTÁGIOS (PRÉ-ALERTA + CORTE) ================", flush=True)
    day1 = [t for t in dec2 if t.metadata["date"] == "2026-11-27"]
    day2 = [t for t in dec2 if t.metadata["date"] == "2026-12-01"]

    prep_std = PrepConfig("Base0.5_1.5_SMA0.8", "hampel", "0.5_1.5", "ratio", "sma_0.8")
    prep_log = PrepConfig("Base0.5_1.5_Log_SMA0.8", "hampel", "0.5_1.5", "log_ratio", "sma_0.8")
    prep_ll = PrepConfig("Base0.5_1.5_LocalLin1.0", "hampel", "0.5_1.5", "ratio", "local_linear_1.0")

    models = [
        ("Unificado_Precisao_Log", lambda: UnifiedCoagulationPredictor(
            prep_cfg=prep_log, feat_set="compact_r_b_10", alpha=40.0, epsilon=1.35, w_knn=0.0, margin=0.70, label="Unificado_Precisao_Log")),
        ("Unificado_Precisao_Ratio", lambda: UnifiedCoagulationPredictor(
            prep_cfg=prep_std, feat_set="compact_r_b_10", alpha=40.0, epsilon=1.35, w_knn=0.0, margin=0.70, label="Unificado_Precisao_Ratio")),
        ("Unificado_Seguro_Ratio", lambda: UnifiedCoagulationPredictor(
            prep_cfg=prep_std, feat_set="all_24", alpha=8.0, epsilon=1.2, w_knn=0.15, margin=0.70, label="Unificado_Seguro_Ratio")),
        ("Unificado_Consenso_LocalLin", lambda: UnifiedCoagulationPredictor(
            prep_cfg=prep_ll, feat_set="compact_r_b_10", alpha=40.0, epsilon=1.35, w_phys=0.30, margin=0.60, label="Unificado_Consenso_LocalLin")),
    ]

    protocols = [
        ("LOO_Dec2", [([t for j, t in enumerate(dec2) if j != i], [dec2[i]]) for i in range(len(dec2))]),
        ("LODO_Dec2", [(day1, day2), (day2, day1)]),
        ("Incremental_Nov18_plus_Dec2", [(nov18 + [t for j, t in enumerate(dec2) if j != i], [dec2[i]]) for i in range(len(dec2))]),
        ("Transfer_Nov18_to_Dec2", [(nov18, dec2)]),
        ("LOO_Nov18_9", [([t for j, t in enumerate(nov18) if j != i], [nov18[i]]) for i in range(len(nov18))]),
    ]

    rows = []
    saved_trajs = {}
    for pname, splits in protocols:
        print(f"\n  --- Protocolo: {pname} ---", flush=True)
        for mname, factory in models:
            pts = []
            for trs, tst in splits:
                m = factory()
                m.fit(trs, calibrate_intervals=True)
                for tr in tst:
                    pts.append(simulate_unified_trial(m, tr))
            s = summarize_results(pts)
            rows.append({"protocol": pname, "model": mname, **s})
            saved_trajs[(pname, mname)] = pts
            print(
                f"    {mname:28s} | MAE={s['mae']:4.2f}m | <=1m={s['within_1m_pct']:3.0f}% | miss={s['miss_pct']:3.0f}% | pen={s['pen']:5.2f} "
                f"| PreOK={s['pre_ok_pct']:3.0f}% (lead={s['pre_lead_min']:4.1f}m) | cov={s['cov_pct']:3.0f}% | w15->2={s['w15']:.1f}->{s['w2']:.1f}",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp3_two_stage_unified.csv", index=False)
    return df, saved_trajs


def generate_plots(exp1_df: pd.DataFrame, exp2_sum: pd.DataFrame, exp2_pt: pd.DataFrame, exp3_trajs: dict) -> None:
    # Gráfico 1: Efeito do Alinhamento t_onset por protocolo
    fig, ax = plt.subplots(figsize=(13, 5.5))
    protos = ["LOO_Nov18_9", "LOO_Nov18_Dec2_Pooled", "Transfer_Nov18_to_Dec2", "LODO_Dec2", "LOO_Dec2"]
    v_show = ["Sem_Onset_Base0.5_1.5", "Onset_1.08_Compact", "Sem_Onset_Safe_All24", "Onset_1.08_Safe_All24"]
    x = np.arange(len(protos))
    w = 0.19
    colors = ["#2563eb", "#60a5fa", "#7c3aed", "#c084fc"]
    for i, v in enumerate(v_show):
        sub = exp1_df[exp1_df["variant"] == v].set_index("protocol")
        vals = [float(sub.loc[p, "mae"]) for p in protos]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=colors[i], label=v)
    ax.set_xticks(x)
    ax.set_xticklabels(protos, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("MAE de Alarme Simétrico (min)")
    ax.set_title("Experimento 1: Alinhamento Causal por t_onset vs Sem Alinhamento (Base [0.5-1.5])", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_GRAFICOS / "exp1_alinhamento_onset_comparacao.png", dpi=150)
    plt.close(fig)

    # Gráfico 2: Adaptação Online 1-Shot e Evolução Cronológica Sequencial em Dec2
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    # Painel A: 1-Shot por dia
    s1 = exp2_sum[exp2_sum["regime"] == "1Shot_Por_Dia"].sort_values("mae")
    y1 = np.arange(len(s1))
    axes[0].barh(y1, s1["mae"], color=["#16a34a" if i < 2 else "#3b82f6" for i in range(len(s1))], alpha=0.88)
    axes[0].set_yticks(y1)
    axes[0].set_yticklabels(s1["strategy"], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("MAE Médio nas 6 Bateladas Seguintes (min)")
    axes[0].set_title("A. Adaptação 1-Shot (Só 1º Ensaio do Dia → Restantes)", fontsize=10.5, fontweight="bold")
    axes[0].grid(True, axis="x", alpha=0.3)
    for i, (_, r) in enumerate(s1.iterrows()):
        axes[0].text(r["mae"] + 0.05, i, f"{r['mae']:.2f}m (pen {r['pen']:.1f})", va="center", fontsize=8)

    # Painel B: Evolução passo a passo cronológica (log16 -> ... -> log23)
    seq = exp2_pt[exp2_pt["regime"] == "Sequencial_Cronologico"]
    for strat, col, mk in [
        ("0_Sem_Adaptacao_HuberSafe", "#9ca3af", "o"),
        ("2_Offset_Aditivo_0.75_HuberSafe", "#f59e0b", "s"),
        ("4_Retreino_Peso2_HuberSafe", "#2563eb", "^"),
        ("3_Retreino_Peso2_HuberPrec", "#16a34a", "D"),
    ]:
        g = seq[seq["strategy"] == strat].sort_values("step")
        axes[1].plot(g["step"], g["sym_abs_err_min"], marker=mk, linewidth=1.8, color=col, label=f"{strat} (MAE {g['sym_abs_err_min'].mean():.2f}m)")
    labels_x = [r.split("/")[1] for r in seq[seq["strategy"] == "0_Sem_Adaptacao_HuberSafe"].sort_values("step")["trial"]]
    axes[1].set_xticks(range(1, len(labels_x) + 1))
    axes[1].set_xticklabels(labels_x, fontsize=9, fontweight="bold")
    axes[1].axvline(4.5, color="crimson", linestyle=":", linewidth=1.2, label="Troca de Dia (27/11 → 01/12)")
    axes[1].set_ylabel("Erro Absoluto por Ensaio (min)")
    axes[1].set_xlabel("Ordem Cronológica Real em Dec2")
    axes[1].set_title("B. Aprendizado Online Sequencial (Treino Inicial = só Nov18)", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.8, loc="upper right")
    fig.suptitle("Experimento 2: Adaptação Online 1-Shot e Sequencial no Sensor QY-31", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_GRAFICOS / "exp2_adaptacao_1shot_e_sequencial_Dec2.png", dpi=150)
    plt.close(fig)

    # Gráfico 3: Sistema de 2 Estágios (Pré-Alerta + Alarme de Corte + Intervalo) em Dec2 (Incremental)
    pts = exp3_trajs[("Incremental_Nov18_plus_Dec2", "Unificado_Seguro_Ratio")]
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6))
    for idx, item in enumerate(pts):
        ax = axes[idx // 4][idx % 4]
        fcs = [f for f in item["forecasts"] if f.t_now <= item["cut_min"] + 1.5]
        t = np.array([f.t_now for f in fcs])
        pt = np.array([f.point_min for f in fcs])
        lo = np.array([f.low_min for f in fcs])
        hi = np.array([f.high_min for f in fcs])
        cut = item["cut_min"]
        ax.fill_between(t, lo, hi, color="#3b82f6", alpha=0.20, label="Intervalo 80%")
        ax.plot(t, pt, color="#1d4ed8", linewidth=1.8, label="Previsão pontual")
        ax.axhline(cut, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Corte real ({cut:.1f}m)")
        ax.plot(t, t, color="gray", linestyle=":", linewidth=1.0)
        if item["pre_alert_min"] is not None:
            ax.axvline(item["pre_alert_min"], color="#f59e0b", linestyle="--", linewidth=1.4,
                       label=f"Pré-alerta ({item['pre_alert_min']:.1f}m)")
        if item["alarm_any_min"] is not None:
            ax.axvline(item["alarm_any_min"], color="#16a34a", linestyle="-.", linewidth=1.5,
                       label=f"Corte ({item['alarm_any_min']:.1f}m)")
        ax.set_title(
            f"{item['trial'].split('/')[1]} | err={item['sym_err_min']:+.2f}m | pré=-{item['pre_alert_lead_min']:.1f}m",
            fontsize=9.2, fontweight="bold",
        )
        ax.set_xlabel("Tempo no log (min)", fontsize=8.5)
        ax.set_ylabel("Corte previsto (min)", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Experimento 3: Sistema Unificado de 2 Estágios (Pré-Alerta + Corte + Intervalo) — Incremental Nov18+Dec2", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_GRAFICOS / "exp3_sistema_2estagios_prealerta_corte_Dec2.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_GRAFICOS.mkdir(parents=True, exist_ok=True)

    dec2 = load_dec2()
    nov18 = load_nov18()

    exp1_df = run_experiment_1_onset(nov18, dec2)
    exp2_sum, exp2_pt = run_experiment_2_online_adaptation(nov18, dec2)
    exp3_df, exp3_trajs = run_experiment_3_two_stage_unified(nov18, dec2)

    generate_plots(exp1_df, exp2_sum, exp2_pt, exp3_trajs)
    print(f"\nTodos os 3 experimentos concluídos e gráficos salvos em {OUT_GRAFICOS}!")


if __name__ == "__main__":
    main()
