"""Estudo aprofundado e estritamente causal focado em Dec2 (log16..log23).

Avalia 15 famílias de algoritmos causais (previsão pontual + intervalo provável que encolhe)
em 4 protocolos rigorosos sem vazamento:
  1. LOO_Dec2: Leave-One-Trial-Out nos 8 ensaios de Dec2
  2. LODO_Dec2: Leave-One-Day-Out (27/11 -> 01/12 e 01/12 -> 27/11)
  3. Transfer_Nov18_to_Dec2: treino em Nov18 (9), teste em Dec2 (8)
  4. Incremental_Nov18_plus_Dec2: treino em Nov18 (9) + 7 de Dec2, teste no 1 restante de Dec2
"""

from __future__ import annotations

from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.algorithms import (
    BaseCutPredictor,
    FixedClockPredictor,
    HybridThresholdML,
    OpticalThresholdKinematic,
    _causal_slope,
    _causal_smooth,
)
from src.data_loader import ROOT, Trial, load_dec2, load_nov18
from src.evaluation import _aggregate, simulate_trial
from src.preprocessing import preprocess_prefix_causal


OUT_DEC2 = ROOT / "output" / "dec2_study"


def _extract_dec2_features(
    sub: pd.DataFrame,
    info: dict[str, float],
    r_target: float,
) -> np.ndarray:
    """Features causais enriquecidas (RGB + cinética + marcos de subida + baseline)."""
    t = sub["t_rel"].to_numpy(dtype=float)
    t_now = float(t[-1])

    r_sm = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t, 0.8)
    g_sm = _causal_smooth(sub["G_norm"].to_numpy(dtype=float), t, 0.8)
    b_sm = _causal_smooth(sub["B_norm"].to_numpy(dtype=float), t, 0.8)

    r_now, g_now, b_now = float(r_sm[-1]), float(g_sm[-1]), float(b_sm[-1])
    log_r = float(np.log(max(r_now, 1e-3)))
    rb_now = float(r_now / max(b_now, 1e-3))
    rg_now = float(r_now / max(g_now, 1e-3))
    prog = float((r_now - 1.0) / max(r_target - 1.0, 0.1))

    s1 = _causal_slope(t, r_sm, 1.0)
    s2 = _causal_slope(t, r_sm, 2.5)
    s5 = _causal_slope(t, r_sm, 5.0)
    accel = s1 - s5

    sb2 = _causal_slope(t, b_sm, 2.5)
    sg2 = _causal_slope(t, g_sm, 2.5)

    # Integral causal da subida de R
    area_r = float(np.trapezoid(np.maximum(0.0, r_sm - 1.0), t)) if len(t) > 1 else 0.0

    # Derivada máxima causal e razão de desaceleração (dr / dr_peak)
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

    # Marcos causais de tempo (se ainda não atingiu, usa t_now)
    idx_120 = np.where(r_sm >= 1.20)[0]
    t_120 = float(t[idx_120[0]]) if len(idx_120) else t_now
    idx_150 = np.where(r_sm >= 1.50)[0]
    t_150 = float(t[idx_150[0]]) if len(idx_150) else t_now
    reached_150 = 1.0 if len(idx_150) else 0.0

    # Baseline óptico inicial normalizado (R0 ~ 6500)
    r0_norm = float(info.get("R0", 6500.0)) / 6500.0
    b0_norm = float(info.get("B0", 950.0)) / 950.0

    return np.asarray(
        [
            t_now,
            r_now - 1.0,
            log_r,
            prog,
            g_now - 1.0,
            b_now - 1.0,
            rb_now - 1.0,
            rg_now - 1.0,
            s1,
            s2,
            s5,
            accel,
            sg2,
            sb2,
            area_r,
            dr_pk,
            t_pk,
            since_pk,
            dr_ratio,
            t_120,
            t_150,
            reached_150,
            r0_norm,
            b0_norm,
        ],
        dtype=float,
    )


class PureRedThreshold(BaseCutPredictor):
    """Limiar puro em R/R0 (versão estritamente causal da análise da planilha Dec2)."""

    name = "Limiar_Red_Puro"

    def _fit_core(self, train_trials: list[Trial]) -> None:
        r_vals = []
        for tr in train_trials:
            sub, info = preprocess_prefix_causal(tr.df, has_rgb=True)
            t = sub["t_rel"].to_numpy(dtype=float)
            r_sm = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t, 0.6)
            idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            r_vals.append(float(r_sm[idx]))
        self.r_thresh = float(np.mean(r_vals))

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t = sub["t_rel"].to_numpy(dtype=float)
        t_now = float(t[-1])
        r_sm = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t, 0.6)
        r_now = float(r_sm[-1])
        if r_now >= self.r_thresh:
            return t_now, True
        sl = _causal_slope(t, r_sm, 2.5)
        if r_now >= 1.25 and sl > 0.015:
            rem = float(np.clip((self.r_thresh - r_now) / sl, 0.0, 20.0))
            return t_now + rem, False
        return max(t_now + 0.5, self.median_cut_rel), False


class AdaptiveR0RedThreshold(BaseCutPredictor):
    """Limiar de R/R0 adaptado causalmente por R0 e atraso inicial de subida (t_120)."""

    name = "Limiar_Red_Adapt_R0_t120"

    def _fit_core(self, train_trials: list[Trial]) -> None:
        x_rows, y_vals = [], []
        for tr in train_trials:
            sub, info = preprocess_prefix_causal(tr.df, has_rgb=True)
            t = sub["t_rel"].to_numpy(dtype=float)
            r_sm = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t, 0.6)
            idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            idx_120 = np.where(r_sm >= 1.20)[0]
            t_120 = float(t[idx_120[0]]) if len(idx_120) else 10.0
            x_rows.append([float(info.get("R0", 6500.0)) / 6500.0, t_120])
            y_vals.append(float(r_sm[idx]))
        self.r_mean = float(np.mean(y_vals))
        self.reg = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
        self.reg.fit(x_rows, y_vals)

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t = sub["t_rel"].to_numpy(dtype=float)
        t_now = float(t[-1])
        r_sm = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t, 0.6)
        r_now = float(r_sm[-1])
        idx_120 = np.where(r_sm >= 1.20)[0]
        if len(idx_120):
            t_120 = float(t[idx_120[0]])
            r_target = float(self.reg.predict([[float(info.get("R0", 6500.0)) / 6500.0, t_120]])[0])
            r_target = float(np.clip(r_target, 1.70, 2.15))
        else:
            r_target = self.r_mean

        if r_now >= r_target:
            return t_now, True
        sl = _causal_slope(t, r_sm, 2.5)
        if r_now >= 1.25 and sl > 0.015:
            rem = float(np.clip((r_target - r_now) / sl, 0.0, 20.0))
            return t_now + rem, False
        return max(t_now + 0.5, self.median_cut_rel), False


class MultiChannelIndexThreshold(BaseCutPredictor):
    """Limiar físico no índice óptico combinado (R/R0 e queda de B/B0: R/B normalizado)."""

    name = "Limiar_Indice_RB"

    def _fit_core(self, train_trials: list[Trial]) -> None:
        vals = []
        for tr in train_trials:
            sub, _ = preprocess_prefix_causal(tr.df, has_rgb=True)
            t = sub["t_rel"].to_numpy(dtype=float)
            r_sm = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t, 0.6)
            b_sm = _causal_smooth(sub["B_norm"].to_numpy(dtype=float), t, 0.6)
            rb = r_sm / np.clip(b_sm, 0.2, None)
            idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            vals.append(float(rb[idx]))
        self.rb_thresh = float(np.median(vals))

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t = sub["t_rel"].to_numpy(dtype=float)
        t_now = float(t[-1])
        r_sm = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t, 0.6)
        b_sm = _causal_smooth(sub["B_norm"].to_numpy(dtype=float), t, 0.6)
        rb = r_sm / np.clip(b_sm, 0.2, None)
        rb_now = float(rb[-1])
        if rb_now >= self.rb_thresh:
            return t_now, True
        sl = _causal_slope(t, rb, 2.5)
        if rb_now >= 1.30 and sl > 0.015:
            rem = float(np.clip((self.rb_thresh - rb_now) / sl, 0.0, 20.0))
            return t_now + rem, False
        return max(t_now + 0.5, self.median_cut_rel), False


class OnlineSigmoidPredictor(BaseCutPredictor):
    """Ajuste sigmoidal causal online (Payne & Castillo) em R/R0."""

    name = "Sigmoide_Causal_Online"

    @staticmethod
    def _sig(t: np.ndarray, a: float, L: float, t0: float, s: float) -> np.ndarray:
        z = np.clip(-(t - t0) / np.maximum(s, 0.5), -30.0, 30.0)
        return a + L / (1.0 + np.exp(z))

    def _fit_core(self, train_trials: list[Trial]) -> None:
        r_vals = []
        for tr in train_trials:
            sub, _ = preprocess_prefix_causal(tr.df, has_rgb=True)
            idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            r_vals.append(float(sub.loc[idx, "R_norm"]))
        self.r_target = float(np.median(r_vals))

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t = sub["t_rel"].to_numpy(dtype=float)
        t_now = float(t[-1])
        r_sm = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t, 0.6)
        r_now = float(r_sm[-1])
        if r_now >= self.r_target:
            return t_now, True
        if t_now < 12.0 or r_now < 1.30:
            return max(t_now + 0.5, self.median_cut_rel), False

        # Subamostrar para velocidade no curve_fit
        gt = np.linspace(t[0], t_now, min(60, len(t)))
        gr = np.interp(gt, t, r_sm)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = curve_fit(
                    self._sig,
                    gt,
                    gr,
                    p0=[1.0, 1.15, 18.0, 4.5],
                    bounds=([0.9, 0.5, 5.0, 1.5], [1.15, 1.6, 35.0, 12.0]),
                    maxfev=400,
                )
            a, L, t0, s = popt
            frac = (self.r_target - a) / max(L, 1e-4)
            if 0.05 < frac < 0.98:
                t_pred = float(t0 - s * np.log(1.0 / frac - 1.0))
                t_pred = float(np.clip(t_pred, t_now, t_now + 20.0))
                # Mistura conservadora conforme R_now se aproxima de r_target
                w = float(np.clip((r_now - 1.30) / 0.45, 0.2, 0.9))
                pred = w * t_pred + (1.0 - w) * max(t_now + 0.5, self.median_cut_rel)
                return float(pred), (pred <= t_now)
        except Exception:
            pass
        return max(t_now + 0.5, self.median_cut_rel), False


class EnrichedMLPredictor(BaseCutPredictor):
    """Regressão causal multi-horizonte com features enriquecidas para Dec2/QY-31."""

    def __init__(self, kind: str = "huber", target_coverage: float = 0.80):
        super().__init__(channel_mode="rgb", target_coverage=target_coverage)
        self.kind = kind
        self.name = f"ML_v2_{kind}"
        self.model = None

    def _fresh_clone(self) -> "EnrichedMLPredictor":
        return EnrichedMLPredictor(kind=self.kind, target_coverage=self.target_coverage)

    def _build_reg(self):
        if self.kind == "huber":
            return HuberRegressor(alpha=8.0, epsilon=1.2, max_iter=1500)
        if self.kind == "ridge":
            return Ridge(alpha=25.0)
        if self.kind == "elasticnet":
            return ElasticNet(alpha=0.25, l1_ratio=0.5, max_iter=3000)
        if self.kind == "svr":
            return SVR(C=3.0, epsilon=0.25, kernel="rbf")
        if self.kind == "extratrees":
            return ExtraTreesRegressor(n_estimators=80, max_depth=4, min_samples_leaf=4, random_state=42)
        raise ValueError(self.kind)

    def _fit_core(self, train_trials: list[Trial]) -> None:
        x_rows, y_rows, w_rows = [], [], []
        for tr in train_trials:
            sub, info = preprocess_prefix_causal(tr.df, has_rgb=True)
            t_cut = float(tr.cut_min - info["t_plate"])
            t_arr = sub["t_rel"].to_numpy(dtype=float)
            for t_q in np.arange(4.0, t_cut + 1e-6, 1.0):
                end_i = int(np.searchsorted(t_arr, t_q, side="right"))
                if end_i < 5:
                    continue
                pref = sub.iloc[:end_i]
                feats = _extract_dec2_features(pref, info, self.primary_target)
                rem = max(0.0, t_cut - float(pref["t_rel"].iloc[-1]))
                x_rows.append(feats)
                y_rows.append(rem)
                # Peso ligeiramente maior perto do corte (últimos 10 min)
                w_rows.append(1.5 if rem <= 10.0 else 1.0)

        x = np.asarray(x_rows, dtype=float)
        y = np.asarray(y_rows, dtype=float)
        w = np.asarray(w_rows, dtype=float)
        reg = self._build_reg()
        self.model = make_pipeline(StandardScaler(), reg)
        step_name = self.model.steps[-1][0]
        if self.kind in {"huber", "ridge", "svr", "extratrees"}:
            self.model.fit(x, y, **{f"{step_name}__sample_weight": w})
        else:
            self.model.fit(x, y)

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t_now = float(sub["t_rel"].iloc[-1])
        feats = _extract_dec2_features(sub, info, self.primary_target)
        rem_hat = float(self.model.predict([feats])[0])
        pred_rel = t_now + max(0.0, rem_hat)
        return pred_rel, (rem_hat <= 0.15)


class TrajectoryKNNPredictor(BaseCutPredictor):
    """KNN causal de trajetórias: compara perfil R/R0 e B/B0 observados até t_now."""

    name = "KNN_Trajetoria_Causal"

    def _fit_core(self, train_trials: list[Trial]) -> None:
        self.bank = []
        for tr in train_trials:
            sub, info = preprocess_prefix_causal(tr.df, has_rgb=True)
            t = sub["t_rel"].to_numpy(dtype=float)
            r_sm = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t, 0.8)
            b_sm = _causal_smooth(sub["B_norm"].to_numpy(dtype=float), t, 0.8)
            self.bank.append(
                {
                    "t": t,
                    "r": r_sm,
                    "b": b_sm,
                    "r0": float(info.get("R0", 6500.0)) / 6500.0,
                    "cut_rel": float(tr.cut_min - info["t_plate"]),
                }
            )

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t = sub["t_rel"].to_numpy(dtype=float)
        t_now = float(t[-1])
        r_sm = _causal_smooth(sub["R_norm"].to_numpy(dtype=float), t, 0.8)
        b_sm = _causal_smooth(sub["B_norm"].to_numpy(dtype=float), t, 0.8)
        r0_q = float(info.get("R0", 6500.0)) / 6500.0

        grid = np.linspace(max(1.0, t[0]), t_now, 15)
        rq = np.interp(grid, t, r_sm)
        bq = np.interp(grid, t, b_sm)

        dists, cuts = [], []
        for item in self.bank:
            rt = np.interp(grid, item["t"], item["r"])
            bt = np.interp(grid, item["t"], item["b"])
            d_curve = float(np.sqrt(np.mean((rq - rt) ** 2) + 2.0 * np.mean((bq - bt) ** 2)))
            d_r0 = abs(r0_q - item["r0"]) * 1.5
            dists.append(d_curve + d_r0 + 1e-4)
            cuts.append(item["cut_rel"])

        order = np.argsort(dists)[: min(4, len(dists))]
        w = np.array([1.0 / (dists[i] ** 2) for i in order])
        pred_rel = float(np.sum(w * np.array([cuts[i] for i in order])) / np.sum(w))
        return pred_rel, (pred_rel <= t_now)


class EnsembleDec2Causal(BaseCutPredictor):
    """Ensemble causal combinando ML_v2 (Huber + Ridge + SVR), KNN de trajetória e Limiar Óptico."""

    def __init__(self, alarm_margin_min: float = 0.0, target_coverage: float = 0.80):
        super().__init__(channel_mode="rgb", target_coverage=target_coverage)
        self.alarm_margin_min = alarm_margin_min
        suffix = "" if alarm_margin_min == 0.0 else f"_Margem{alarm_margin_min:.1f}m"
        self.name = f"Ensemble_Causal_Dec2{suffix}"
        self.members: list[tuple[float, BaseCutPredictor]] = []

    def _fresh_clone(self) -> "EnsembleDec2Causal":
        return EnsembleDec2Causal(alarm_margin_min=self.alarm_margin_min, target_coverage=self.target_coverage)

    def _fit_core(self, train_trials: list[Trial]) -> None:
        self.members = [
            (0.30, EnrichedMLPredictor(kind="huber")),
            (0.25, EnrichedMLPredictor(kind="ridge")),
            (0.20, EnrichedMLPredictor(kind="svr")),
            (0.15, TrajectoryKNNPredictor()),
            (0.10, OpticalThresholdKinematic(channel_mode="rgb")),
        ]
        for _, m in self.members:
            m.fit(train_trials, calibrate_intervals=False)

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t_now = float(sub["t_rel"].iloc[-1])
        preds = []
        weights = []
        for w, m in self.members:
            p, _ = m._predict_point_core(sub, info)
            preds.append(p)
            weights.append(w)
        pred_rel = float(np.sum(np.array(weights) * np.array(preds)) / np.sum(weights))
        pred_adj = pred_rel - self.alarm_margin_min
        return pred_rel, (pred_adj <= t_now)


def get_models():
    return [
        ("Relogio_Fixo", lambda: FixedClockPredictor(channel_mode="rgb")),
        ("Limiar_Red_Puro", lambda: PureRedThreshold()),
        ("Limiar_Optico_Red", lambda: OpticalThresholdKinematic(channel_mode="rgb")),
        ("Limiar_Red_Adapt_R0_t120", lambda: AdaptiveR0RedThreshold()),
        ("Limiar_Indice_RB", lambda: MultiChannelIndexThreshold()),
        ("Sigmoide_Causal_Online", lambda: OnlineSigmoidPredictor()),
        ("Hibrido_Limiar_ML_RGB", lambda: HybridThresholdML(channel_mode="rgb")),
        ("ML_v2_huber", lambda: EnrichedMLPredictor(kind="huber")),
        ("ML_v2_ridge", lambda: EnrichedMLPredictor(kind="ridge")),
        ("ML_v2_elasticnet", lambda: EnrichedMLPredictor(kind="elasticnet")),
        ("ML_v2_svr", lambda: EnrichedMLPredictor(kind="svr")),
        ("ML_v2_extratrees", lambda: EnrichedMLPredictor(kind="extratrees")),
        ("KNN_Trajetoria_Causal", lambda: TrajectoryKNNPredictor()),
        ("Ensemble_Causal_Dec2", lambda: EnsembleDec2Causal(alarm_margin_min=0.0)),
        ("Ensemble_Causal_Dec2_Margem0.8m", lambda: EnsembleDec2Causal(alarm_margin_min=0.8)),
    ]


def eval_protocol(name: str, splits: list[tuple[list[Trial], list[Trial]]], factory) -> tuple[dict, list[dict]]:
    per_trial = []
    for train_trs, test_trs in splits:
        model = factory()
        model.fit(train_trs, calibrate_intervals=True)
        for tr in test_trs:
            per_trial.append(simulate_trial(model, tr))
    return _aggregate(per_trial), per_trial


def plot_dec2_comparison(df: pd.DataFrame, out_path: Path) -> None:
    protos = ["LOO_Dec2", "LODO_Dec2", "Transfer_Nov18_to_Dec2", "Incremental_Nov18_plus_Dec2"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    for ax, p in zip(axes.flat, protos):
        s = df[df["protocol"] == p].sort_values("alarm_mae_sym_min")
        y = np.arange(len(s))
        ax.barh(y - 0.18, s["alarm_mae_sym_min"], height=0.35, color="#2563eb", label="MAE Alarme Sim.")
        ax.barh(y + 0.18, s["mae_h2"], height=0.35, color="#10b981", label="MAE a -2 min")
        ax.set_yticks(y)
        ax.set_yticklabels(s["model"], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Erro Absoluto Médio (min)")
        ax.set_title(p, fontsize=11, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        if p == protos[0]:
            ax.legend(fontsize=8.5)
    fig.suptitle("Estudo Profundo Dec2: Comparação de 15 Algoritmos Causais em 4 Protocolos", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_best_dec2_trajectories(per_trial: list[dict], title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.5))
    for idx, item in enumerate(per_trial):
        ax = axes[idx // 4][idx % 4]
        fcs = [f for f in item["forecasts"] if f.t_now <= item["cut_min"] + 1.5]
        t = np.array([f.t_now for f in fcs])
        pt = np.array([f.point_min for f in fcs])
        lo = np.array([f.low_min for f in fcs])
        hi = np.array([f.high_min for f in fcs])
        cut = item["cut_min"]
        ax.fill_between(t, lo, hi, color="#3b82f6", alpha=0.22, label="Intervalo 80%")
        ax.plot(t, pt, color="#1d4ed8", linewidth=1.8, label="Previsão pontual")
        ax.axhline(cut, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Corte ({cut:.1f}m)")
        ax.plot(t, t, color="gray", linestyle=":", linewidth=1.0)
        if item["alarm_any_min"] is not None:
            ax.axvline(item["alarm_any_min"], color="#16a34a", linestyle="-.", linewidth=1.3,
                       label=f"Alarme ({item['alarm_any_min']:.1f}m)")
        ax.set_title(f"{item['trial'].split('/')[1]} | err={item['sym_err_min']:+.2f}m | h2={item.get('mae_h2', np.nan):.2f}m", fontsize=9.5)
        ax.set_xlabel("Tempo no log (min)", fontsize=8.5)
        ax.set_ylabel("Corte previsto (min)", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DEC2.mkdir(parents=True, exist_ok=True)
    dec2 = load_dec2()
    nov18 = load_nov18()

    day1 = [t for t in dec2 if t.metadata["date"] == "2026-11-27"]
    day2 = [t for t in dec2 if t.metadata["date"] == "2026-12-01"]

    protocols = [
        ("LOO_Dec2", [([t for j, t in enumerate(dec2) if j != i], [dec2[i]]) for i in range(len(dec2))]),
        ("LODO_Dec2", [(day1, day2), (day2, day1)]),
        ("Transfer_Nov18_to_Dec2", [(nov18, dec2)]),
        ("Incremental_Nov18_plus_Dec2", [(nov18 + [t for j, t in enumerate(dec2) if j != i], [dec2[i]]) for i in range(len(dec2))]),
    ]

    summary_rows = []
    trial_rows = []
    trajectories: dict[tuple[str, str], list[dict]] = {}

    for pname, splits in protocols:
        print(f"\n=== Protocolo: {pname} ===", flush=True)
        for mname, factory in get_models():
            agg, per_trial = eval_protocol(pname, splits, factory)
            summary_rows.append({"protocol": pname, "model": mname, **agg})
            for pt in per_trial:
                trial_rows.append(
                    {
                        "protocol": pname,
                        "model": mname,
                        "trial": pt["trial"],
                        "cut_min": pt["cut_min"],
                        "alarm_any_min": pt["alarm_any_min"],
                        "sym_err_min": pt["sym_err_min"],
                        "sym_abs_err_min": pt["sym_abs_err_min"],
                        "penalized_err_min": pt["penalized_err_min"],
                        "missed_before_cut": pt["missed_before_cut"],
                        "mae_stream_min": pt["mae_stream_min"],
                        "mae_h10": pt.get("mae_h10", np.nan),
                        "mae_h5": pt.get("mae_h5", np.nan),
                        "mae_h2": pt.get("mae_h2", np.nan),
                        "mae_h1": pt.get("mae_h1", np.nan),
                        "cov_all": pt["cov_all"],
                        "width_h15": pt.get("width_h15", np.nan),
                        "width_h5": pt.get("width_h5", np.nan),
                        "width_h2": pt.get("width_h2", np.nan),
                    }
                )
            trajectories[(pname, mname)] = per_trial
            print(
                f"  {mname:32s} | MAE_al={agg['alarm_mae_sym_min']:4.2f}m | bias={agg['alarm_bias_min']:+5.2f}m "
                f"| miss={agg['miss_rate']*100:4.0f}% | pen={agg['penalized_err_min']:5.2f} "
                f"| h5={agg['mae_h5']:4.2f} | h2={agg['mae_h2']:4.2f} | cov={agg['cov_all']*100:4.0f}% "
                f"| w15->2={agg['width_h15']:4.1f}->{agg['width_h2']:4.1f}",
                flush=True,
            )

    sum_df = pd.DataFrame(summary_rows)
    tr_df = pd.DataFrame(trial_rows)
    sum_df.to_csv(OUT_DEC2 / "dec2_benchmark_summary.csv", index=False)
    tr_df.to_csv(OUT_DEC2 / "dec2_benchmark_per_trial.csv", index=False)

    plot_dec2_comparison(sum_df, OUT_DEC2 / "dec2_15_models_comparison.png")

    # Plotar melhor modelo (excluindo Relogio_Fixo) em LOO_Dec2, LODO_Dec2 e Transfer_Nov18_to_Dec2
    for pname in ["LOO_Dec2", "LODO_Dec2", "Transfer_Nov18_to_Dec2", "Incremental_Nov18_plus_Dec2"]:
        cand = sum_df[(sum_df["protocol"] == pname) & (sum_df["model"] != "Relogio_Fixo")].sort_values("alarm_mae_sym_min")
        best_m = str(cand.iloc[0]["model"])
        plot_best_dec2_trajectories(
            trajectories[(pname, best_m)],
            f"{pname} — Melhor Modelo Sensorial: {best_m}",
            OUT_DEC2 / f"best_trajectories_{pname}_{best_m}.png",
        )

    print(f"\nConcluído! Resultados salvos em {OUT_DEC2}")


if __name__ == "__main__":
    main()
