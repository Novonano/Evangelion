"""Etapa 2B: Família enxuta de algoritmos causais escalonados por `n`,
com calibrador conformal de intervalo provável que encolhe e saída em 2 estágios.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evangelion.io_loader import SeriesTrial
from evangelion.preprocessing import PrepSpec, causal_slope, preprocess_series_causal


@dataclass
class EvangelionForecast:
    t_now: float
    t_rel_now: float
    point_min: float
    low_min: float
    high_min: float
    pre_alert_triggered: bool
    alarm_triggered: bool
    stage: str  # "AGUARDANDO" | "PRE_ALERTA" | "CORTE"


class ShrinkingIntervalCalibrator:
    """Calibrador conformal de intervalo provável que encolhe conforme o corte se aproxima."""

    def __init__(self, target_coverage: float = 0.80, min_half_width: float = 0.5):
        self.target_coverage = target_coverage
        self.min_half_width = min_half_width
        self.a = 1.0
        self.b = 0.12
        self.scale = 1.0

    def fit(self, rem_hats: np.ndarray, abs_errors: np.ndarray) -> None:
        if len(rem_hats) < 5:
            self.a, self.b, self.scale = 1.5, 0.12, 1.0
            return
        r = np.maximum(0.0, np.asarray(rem_hats, dtype=float))
        e = np.maximum(0.0, np.asarray(abs_errors, dtype=float))
        if np.std(r) > 0.5:
            slope, intercept = np.polyfit(r, e, 1)
            self.b = float(max(0.03, slope))
            self.a = float(max(self.min_half_width, intercept))
        else:
            self.b = 0.05
            self.a = float(max(self.min_half_width, np.median(e)))

        base_w = np.maximum(self.min_half_width, self.a + self.b * r)
        ratios = e / base_w
        n = len(ratios)
        q_level = min(1.0, np.ceil((n + 1) * self.target_coverage) / n)
        self.scale = float(max(0.5, np.quantile(ratios, q_level)))

    def half_width(self, rem_hat: float) -> float:
        rem = max(0.0, float(rem_hat))
        return float(max(self.min_half_width, self.scale * (self.a + self.b * rem)))


def detect_onset_causal(sub: pd.DataFrame, onset_delta: float, sign: float, min_t_rel: float = 1.5, sustain: int = 3) -> tuple[bool, float]:
    """Detecta causalmente o despertar da curva primária (`P_norm` desloca `onset_delta` na direção `sign`)."""
    t = sub["t_rel"].to_numpy(dtype=float)
    p = sub["P_norm"].to_numpy(dtype=float)
    mask = t >= min_t_rel
    if mask.sum() < sustain:
        return False, float(t[-1]) if len(t) else 0.0
    tm, pm = t[mask], p[mask]
    above = ((pm - 1.0) * sign) >= onset_delta
    cnt = 0
    for i, fl in enumerate(above):
        if fl:
            cnt += 1
            if cnt >= sustain:
                return True, float(tm[i - sustain + 1])
        else:
            cnt = 0
    return False, float(t[-1])


def extract_features_causal(
    sub: pd.DataFrame,
    info: dict[str, float],
    p_target: float,
    p_sign: float,
    use_rgb_features: bool = False,
    full_rgb: bool = False,
    use_onset: bool = False,
    onset_delta: float = 0.06,
) -> np.ndarray:
    """Extrai vetor de features causais (compacto ou completo RGB, com ou sem t_onset)."""
    t = sub["t_rel"].to_numpy(dtype=float)
    p = sub["P_norm"].to_numpy(dtype=float)
    t_now = float(t[-1])
    p_now = float(p[-1])
    span = max(abs(p_target - 1.0), 0.04)
    p_delta = (p_now - 1.0) * p_sign
    prog = p_delta / span

    s2 = causal_slope(t, p, 2.5) * p_sign
    s5 = causal_slope(t, p, 5.0) * p_sign
    area = float(np.trapezoid(np.maximum(0.0, (p - 1.0) * p_sign), t)) if len(t) > 1 else 0.0

    # Marco causal de 20% da subida típica
    idx_20 = np.where((p - 1.0) * p_sign >= 0.20 * span)[0]
    t_20 = float(t[idx_20[0]]) if len(idx_20) else t_now
    p0_norm = float(info.get("P0", 1.0))

    feats = [t_now, p_delta, prog, s2, s5, area, t_20, np.log1p(max(0.0, p0_norm))]

    # Só usa canais extras RGB se TODOS os ensaios do treino tiverem RGB (evita mistura em pastas heterogêneas)
    has_rgb = use_rgb_features and all(f"{c}_norm" in sub.columns for c in ("red", "green", "blue"))
    if has_rgb:
        b = sub["blue_norm"].to_numpy(dtype=float)
        g = sub["green_norm"].to_numpy(dtype=float)
        pb_delta = p_now / max(float(b[-1]), 0.1) - 1.0
        feats.extend([float(b[-1] - 1.0), pb_delta])

        if full_rgb:
            s1 = causal_slope(t, p, 1.0) * p_sign
            accel = s1 - s5
            sg2 = causal_slope(t, g, 2.5)
            sb2 = causal_slope(t, b, 2.5)
            pg_delta = p_now / max(float(g[-1]), 0.1) - 1.0
            idx_50 = np.where((p - 1.0) * p_sign >= 0.50 * span)[0]
            t_50 = float(t[idx_50[0]]) if len(idx_50) else t_now
            b0_norm = np.log1p(max(0.0, float(info.get("blue_0", 1.0))))
            feats.extend([float(g[-1] - 1.0), pg_delta, s1, accel, sg2, sb2, t_50, b0_norm])
    elif full_rgb:
        s1 = causal_slope(t, p, 1.0) * p_sign
        feats.extend([s1, s1 - s5])

    if use_onset:
        found, t_on = detect_onset_causal(sub, onset_delta=onset_delta, sign=p_sign)
        t_since = max(0.0, t_now - t_on) if found else 0.0
        feats.extend([1.0 if found else 0.0, t_on, t_since])

    return np.asarray(feats, dtype=float)


class EvangelionModel:
    """Classe base para todos os modelos candidatos do Router Evangelion."""

    name: str = "Base"
    complexity_rank: int = 1
    is_baseline: bool = False

    def __init__(self, prep_spec: PrepSpec, margin_min: float = 0.6, pre_alert_lead_min: float = 3.5):
        self.prep_spec = prep_spec
        self.margin_min = margin_min
        self.pre_alert_lead_min = pre_alert_lead_min
        self.calibrator = ShrinkingIntervalCalibrator(target_coverage=0.80)
        self.median_cut_rel = 25.0
        self.p_target = 1.20
        self.p_sign = 1.0
        self.onset_delta = 0.06
        self.use_rgb_features = False

    def _compute_stats(self, train_trials: list[SeriesTrial]) -> list[tuple[SeriesTrial, pd.DataFrame, dict[str, float], float]]:
        self.use_rgb_features = all(all(c in tr.channels for c in ("red", "green", "blue")) for tr in train_trials)
        prepped = []
        cuts, p_cuts = [], []
        for tr in train_trials:
            sub, info = preprocess_series_causal(tr.df, self.prep_spec)
            t_rel_cut = float(tr.cut_min - info["t_plate"])
            idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            cuts.append(t_rel_cut)
            p_cuts.append(float(sub.loc[idx, "P_norm"]))
            prepped.append((tr, sub, info, t_rel_cut))
        self.median_cut_rel = float(np.median(cuts)) if cuts else 25.0
        self.p_target = float(np.median(p_cuts)) if p_cuts else 1.20
        self.p_sign = 1.0 if self.p_target >= 1.0 else -1.0
        self.onset_delta = max(0.03, 0.10 * abs(self.p_target - 1.0))
        return prepped

    def fit(self, train_trials: list[SeriesTrial]) -> "EvangelionModel":
        prepped = self._compute_stats(train_trials)
        self._fit_core(prepped)
        return self

    def _fit_core(self, prepped: list[tuple[SeriesTrial, pd.DataFrame, dict[str, float], float]]) -> None:
        raise NotImplementedError

    def _predict_rel(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        raise NotImplementedError

    def predict_preprocessed(self, sub: pd.DataFrame, info: dict[str, float]) -> EvangelionForecast:
        t_now = float(sub["time_min"].iloc[-1])
        t_plate = float(info["t_plate"])
        t_rel_now = float(t_now - t_plate)
        pred_rel, alarm = self._predict_rel(sub, info)
        point_min = float(t_plate + pred_rel)
        if (point_min - self.margin_min) <= t_now:
            alarm = True
        rem_hat = max(0.0, point_min - t_now)
        hw = max(self.calibrator.half_width(rem_hat), 1.15 * self.margin_min)
        if not alarm:
            low_min = max(t_now, point_min - hw)
            high_min = max(low_min, point_min + hw)
        else:
            low_min = max(t_plate, min(t_now, point_min - hw))
            high_min = max(low_min, t_now, point_min + hw)

        pre_alert = (point_min - t_now <= self.pre_alert_lead_min) or alarm
        stage = "CORTE" if alarm else ("PRE_ALERTA" if pre_alert else "AGUARDANDO")
        return EvangelionForecast(
            t_now=t_now,
            t_rel_now=t_rel_now,
            point_min=point_min,
            low_min=float(low_min),
            high_min=float(high_min),
            pre_alert_triggered=bool(pre_alert),
            alarm_triggered=bool(alarm),
            stage=stage,
        )

    def predict_prefix(self, prefix_df: pd.DataFrame) -> EvangelionForecast:
        sub, info = preprocess_series_causal(prefix_df, self.prep_spec)
        return self.predict_preprocessed(sub, info)


class M0ClockBaseline(EvangelionModel):
    name = "M0_Relogio_Fixo"
    complexity_rank = 0
    is_baseline = True

    def __init__(self, prep_spec: PrepSpec):
        super().__init__(prep_spec, margin_min=0.0)

    def _fit_core(self, prepped) -> None:
        pass

    def _predict_rel(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t_now = float(sub["t_rel"].iloc[-1])
        return self.median_cut_rel, (t_now >= self.median_cut_rel)


class M1PhysicalThreshold(EvangelionModel):
    """M1: Limiar físico causal no canal primário (1 parâmetro: P_target + extrapolação cinemática)."""

    name = "M1_Limiar_Fisico"
    complexity_rank = 1

    def __init__(self, prep_spec: PrepSpec):
        super().__init__(prep_spec, margin_min=0.0)
        self.min_slope = 0.005

    def _fit_core(self, prepped) -> None:
        p_vals, slopes = [], []
        for tr, sub, _, t_cut in prepped:
            idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            p_vals.append(float(sub.loc[idx, "P_norm"]))
            t = sub["t_rel"].to_numpy(dtype=float)
            p = sub["P_norm"].to_numpy(dtype=float)
            m = (t >= t_cut - 6.0) & (t <= t_cut)
            if m.sum() >= 3:
                sl = causal_slope(t[m], p[m], 6.0) * self.p_sign
                if sl > 1e-4:
                    slopes.append(sl)
        self.p_target = float(np.mean(p_vals)) if p_vals else self.p_target
        if slopes:
            self.min_slope = float(max(1e-4, 0.35 * np.median(slopes)))

    def _predict_rel(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t = sub["t_rel"].to_numpy(dtype=float)
        p = sub["P_norm"].to_numpy(dtype=float)
        t_now = float(t[-1])
        p_now = float(p[-1])
        gap = self.p_sign * (self.p_target - p_now)
        if gap <= 0.0:
            return t_now, True
        span = max(abs(self.p_target - 1.0), 0.04)
        prog = float(np.clip(1.0 - gap / span, 0.0, 1.3))
        sl = causal_slope(t, p, 2.5) * self.p_sign
        if prog >= 0.25 and sl > 0.4 * self.min_slope:
            rem = float(np.clip(gap / max(sl, self.min_slope), 0.0, 22.0))
            w = float(np.clip((prog - 0.25) / 0.50, 0.0, 1.0))
            return w * (t_now + rem) + (1.0 - w) * max(t_now + 0.5, self.median_cut_rel), False
        return max(t_now + 0.5, self.median_cut_rel), False


class M2HuberCompact(EvangelionModel):
    """M2: Huber direct_cut super-regularizado com features compactas (baixa variância)."""

    name = "M2_Huber_Compact"
    complexity_rank = 2

    def __init__(self, prep_spec: PrepSpec, alpha: float = 40.0, epsilon: float = 1.35, margin_min: float = 0.65):
        super().__init__(prep_spec, margin_min=margin_min)
        self.alpha = alpha
        self.epsilon = epsilon
        self.reg = None

    def _fit_core(self, prepped) -> None:
        X, y, w = [], [], []
        for _, sub, info, t_cut in prepped:
            t_arr = sub["t_rel"].to_numpy(dtype=float)
            for t_q in np.arange(4.0, t_cut + 1e-6, 1.0):
                end_i = int(np.searchsorted(t_arr, t_q, side="right"))
                if end_i < 4:
                    continue
                pref = sub.iloc[:end_i]
                f = extract_features_causal(
                    pref, info, self.p_target, self.p_sign, use_rgb_features=self.use_rgb_features, full_rgb=False, use_onset=False
                )
                rem = max(0.0, t_cut - float(pref["t_rel"].iloc[-1]))
                X.append(f)
                y.append(t_cut)
                w.append(1.5 if rem <= 10.0 else 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.reg = make_pipeline(StandardScaler(), HuberRegressor(alpha=self.alpha, epsilon=self.epsilon, max_iter=1500))
            self.reg.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float), huberregressor__sample_weight=np.asarray(w, dtype=float))

    def _predict_rel(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t_now = float(sub["t_rel"].iloc[-1])
        f = extract_features_causal(
            sub, info, self.p_target, self.p_sign, use_rgb_features=self.use_rgb_features, full_rgb=False, use_onset=False
        )
        pred = float(self.reg.predict([f])[0])
        return pred, ((pred - self.margin_min) <= t_now)


class M3TrajectoryKNN(EvangelionModel):
    """M3: KNN causal de trajetórias normalizadas no prefixo observado [0, t_now]."""

    name = "M3_KNN_Trajetoria"
    complexity_rank = 3

    def __init__(self, prep_spec: PrepSpec, k: int = 4, margin_min: float = 0.4):
        super().__init__(prep_spec, margin_min=margin_min)
        self.k = k
        self.bank: list[dict] = []

    def _fit_core(self, prepped) -> None:
        self.bank = []
        for _, sub, info, t_cut in prepped:
            has_b = "blue_norm" in sub.columns and self.prep_spec.primary_channel != "blue"
            self.bank.append(
                {
                    "t": sub["t_rel"].to_numpy(dtype=float),
                    "p": sub["P_norm"].to_numpy(dtype=float),
                    "b": sub["blue_norm"].to_numpy(dtype=float) if has_b else None,
                    "p0": float(info.get("P0", 1.0)),
                    "cut_rel": t_cut,
                }
            )
        self.p0_scale = max(1.0, float(np.median([x["p0"] for x in self.bank])))

    def _predict_rel(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t = sub["t_rel"].to_numpy(dtype=float)
        p = sub["P_norm"].to_numpy(dtype=float)
        has_b = "blue_norm" in sub.columns and self.prep_spec.primary_channel != "blue"
        b = sub["blue_norm"].to_numpy(dtype=float) if has_b else None
        t_now = float(t[-1])
        grid = np.linspace(max(0.5, t[0]), t_now, 15)
        pq = np.interp(grid, t, p)
        bq = np.interp(grid, t, b) if b is not None else None
        p0_q = float(info.get("P0", 1.0)) / self.p0_scale

        dists, cuts = [], []
        for item in self.bank:
            pt = np.interp(grid, item["t"], item["p"])
            d = float(np.mean((pq - pt) ** 2))
            if bq is not None and item["b"] is not None:
                bt = np.interp(grid, item["t"], item["b"])
                d += 2.0 * float(np.mean((bq - bt) ** 2))
            d = float(np.sqrt(d)) + 1.2 * abs(p0_q - item["p0"] / self.p0_scale) + 1e-4
            dists.append(d)
            cuts.append(item["cut_rel"])

        order = np.argsort(dists)[: min(self.k, len(dists))]
        w = np.array([1.0 / (dists[i] ** 2) for i in order])
        pred = float(np.sum(w * np.array([cuts[i] for i in order])) / np.sum(w))
        return pred, ((pred - self.margin_min) <= t_now)


class M4ConsensusHuberPhysical(EvangelionModel):
    """M4: Consenso causal entre M2_Huber_Compact (70%) e M1_Limiar_Fisico (30%)."""

    name = "M4_Consenso_Huber_Limiar"
    complexity_rank = 4

    def __init__(self, prep_spec: PrepSpec, margin_min: float = 0.55):
        super().__init__(prep_spec, margin_min=margin_min)
        self.m_huber = M2HuberCompact(prep_spec, margin_min=margin_min)
        self.m_phys = M1PhysicalThreshold(prep_spec)

    def _fit_core(self, prepped) -> None:
        self.m_huber.median_cut_rel = self.median_cut_rel
        self.m_huber.p_target = self.p_target
        self.m_huber.p_sign = self.p_sign
        self.m_huber.use_rgb_features = self.use_rgb_features
        self.m_huber._fit_core(prepped)

        self.m_phys.median_cut_rel = self.median_cut_rel
        self.m_phys.p_target = self.p_target
        self.m_phys.p_sign = self.p_sign
        self.m_phys._fit_core(prepped)

    def _predict_rel(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t_now = float(sub["t_rel"].iloc[-1])
        p_h, _ = self.m_huber._predict_rel(sub, info)
        p_f, _ = self.m_phys._predict_rel(sub, info)
        pred = 0.70 * p_h + 0.30 * p_f
        return pred, ((pred - self.margin_min) <= t_now)


class M5HuberFullKNN(EvangelionModel):
    """M5: Huber com features completas RGB + 15% KNN de trajetória (liberado para n >= 9)."""

    name = "M5_Huber_Full_KNN"
    complexity_rank = 5

    def __init__(self, prep_spec: PrepSpec, alpha: float = 10.0, epsilon: float = 1.2, margin_min: float = 0.70):
        super().__init__(prep_spec, margin_min=margin_min)
        self.alpha = alpha
        self.epsilon = epsilon
        self.reg = None
        self.knn = M3TrajectoryKNN(prep_spec, k=4, margin_min=margin_min)

    def _fit_core(self, prepped) -> None:
        X, y, w = [], [], []
        for _, sub, info, t_cut in prepped:
            t_arr = sub["t_rel"].to_numpy(dtype=float)
            for t_q in np.arange(4.0, t_cut + 1e-6, 1.0):
                end_i = int(np.searchsorted(t_arr, t_q, side="right"))
                if end_i < 4:
                    continue
                pref = sub.iloc[:end_i]
                f = extract_features_causal(
                    pref, info, self.p_target, self.p_sign, use_rgb_features=self.use_rgb_features, full_rgb=True, use_onset=False
                )
                rem = max(0.0, t_cut - float(pref["t_rel"].iloc[-1]))
                X.append(f)
                y.append(t_cut)
                w.append(1.5 if rem <= 10.0 else 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.reg = make_pipeline(StandardScaler(), HuberRegressor(alpha=self.alpha, epsilon=self.epsilon, max_iter=1500))
            self.reg.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float), huberregressor__sample_weight=np.asarray(w, dtype=float))
        self.knn._fit_core(prepped)

    def _predict_rel(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t_now = float(sub["t_rel"].iloc[-1])
        f = extract_features_causal(
            sub, info, self.p_target, self.p_sign, use_rgb_features=self.use_rgb_features, full_rgb=True, use_onset=False
        )
        p_h = float(self.reg.predict([f])[0])
        p_k, _ = self.knn._predict_rel(sub, info)
        pred = 0.85 * p_h + 0.15 * p_k
        return pred, ((pred - self.margin_min) <= t_now)


class M6HuberOnset(EvangelionModel):
    """M6: Huber direct_cut com alinhamento causal pelo despertar da curva `t_onset`."""

    name = "M6_Huber_Onset"
    complexity_rank = 6

    def __init__(self, prep_spec: PrepSpec, alpha: float = 25.0, epsilon: float = 1.35, margin_min: float = 0.70):
        super().__init__(prep_spec, margin_min=margin_min)
        self.alpha = alpha
        self.epsilon = epsilon
        self.reg = None

    def _fit_core(self, prepped) -> None:
        X, y, w = [], [], []
        for _, sub, info, t_cut in prepped:
            t_arr = sub["t_rel"].to_numpy(dtype=float)
            for t_q in np.arange(4.0, t_cut + 1e-6, 1.0):
                end_i = int(np.searchsorted(t_arr, t_q, side="right"))
                if end_i < 4:
                    continue
                pref = sub.iloc[:end_i]
                f = extract_features_causal(
                    pref, info, self.p_target, self.p_sign, use_rgb_features=self.use_rgb_features, full_rgb=False, use_onset=True, onset_delta=self.onset_delta
                )
                found, t_on = detect_onset_causal(pref, onset_delta=self.onset_delta, sign=self.p_sign)
                rem = max(0.0, t_cut - float(pref["t_rel"].iloc[-1]))
                X.append(f)
                y.append((t_cut - t_on) if found else t_cut)
                w.append(1.5 if rem <= 10.0 else 1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.reg = make_pipeline(StandardScaler(), HuberRegressor(alpha=self.alpha, epsilon=self.epsilon, max_iter=1500))
            self.reg.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float), huberregressor__sample_weight=np.asarray(w, dtype=float))

    def _predict_rel(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t_now = float(sub["t_rel"].iloc[-1])
        f = extract_features_causal(
            sub, info, self.p_target, self.p_sign, use_rgb_features=self.use_rgb_features, full_rgb=False, use_onset=True, onset_delta=self.onset_delta
        )
        raw = float(self.reg.predict([f])[0])
        found, t_on = detect_onset_causal(sub, onset_delta=self.onset_delta, sign=self.p_sign)
        pred = (t_on + raw) if found else raw
        return pred, ((pred - self.margin_min) <= t_now)
