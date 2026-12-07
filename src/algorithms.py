"""Algoritmos causais de previsão pontual e intervalo provável dinâmico do ponto de corte.

Todos os modelos recebem exclusivamente o prefixo observado até `t_now` (`t <= t_now`)
e retornam `CutForecast(point_min, low_min, high_min, alarm_triggered)`.
O intervalo provável [low_min, high_min] é calibrado por resíduos out-of-fold no treino
e encolhe monotonicamente conforme o tempo restante previsto diminui.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import Trial
from src.preprocessing import preprocess_prefix_causal


@dataclass
class CutForecast:
    t_now: float
    t_rel_now: float
    point_min: float
    low_min: float
    high_min: float
    alarm_triggered: bool


def _causal_smooth(values: np.ndarray, times: np.ndarray, win_min: float = 0.5) -> np.ndarray:
    """Média móvel estritamente causal vetorizada sobre janela temporal [t - win_min, t]."""
    n = len(values)
    if n <= 1:
        return np.asarray(values, dtype=float).copy()
    v = np.asarray(values, dtype=float)
    t = np.asarray(times, dtype=float)
    left = np.searchsorted(t, t - win_min, side="left")
    csum = np.concatenate(([0.0], np.cumsum(v)))
    counts = np.arange(n) - left + 1
    return (csum[1:] - csum[left]) / counts


def _causal_slope(times: np.ndarray, values: np.ndarray, win_min: float) -> float:
    """Inclinação linear causal nos últimos `win_min` minutos."""
    if len(times) < 2:
        return 0.0
    mask = times >= times[-1] - win_min
    if mask.sum() < 2:
        return float((values[-1] - values[-2]) / max(times[-1] - times[-2], 1e-4))
    t_w = times[mask] - times[mask][0]
    y_w = values[mask]
    if t_w[-1] < 1e-4:
        return 0.0
    return float(np.polyfit(t_w, y_w, 1)[0])


def _extract_causal_features(
    sub: pd.DataFrame,
    channel_mode: str,
    primary_target: float,
    primary_sign: float,
) -> np.ndarray:
    """Extrai vetor de características causais a partir do prefixo já pré-processado."""
    t_rel = sub["t_rel"].to_numpy(dtype=float)
    t_last = float(t_rel[-1])

    primary_col = "R_norm" if (channel_mode == "rgb" and "R_norm" in sub.columns) else "B_norm"
    p_raw = sub[primary_col].to_numpy(dtype=float)
    p_sm = _causal_smooth(p_raw, t_rel, win_min=0.6)
    p_now = float(p_sm[-1])

    denom = max(abs(primary_target - 1.0), 0.05)
    progress = float(primary_sign * (p_now - 1.0) / denom)

    s1 = _causal_slope(t_rel, p_sm, 1.0) * primary_sign
    s2 = _causal_slope(t_rel, p_sm, 2.0) * primary_sign
    s4 = _causal_slope(t_rel, p_sm, 4.0) * primary_sign
    accel = s1 - s4

    # Integral causal do avanço óptico
    area = float(np.trapezoid(np.maximum(0.0, primary_sign * (p_sm - 1.0)), t_rel)) if len(t_rel) > 1 else 0.0

    # Inflexão causal aproximada (Payne & Castillo: instante de derivada máxima até agora)
    # Calcula derivada causal em janelas de ~1.5 min nos pontos observados
    if len(t_rel) >= 6:
        # Subamostrar para grade de ~0.5 min para estabilidade e velocidade
        grid_t = np.arange(max(1.0, t_rel[0]), t_last + 1e-6, 0.5)
        if len(grid_t) >= 4:
            grid_y = np.interp(grid_t, t_rel, p_sm)
            dy = np.diff(grid_y) / np.diff(grid_t) * primary_sign
            best_i = int(np.argmax(dy))
            max_slope = float(dy[best_i])
            t_at_max = float(grid_t[best_i + 1])
            time_since_peak = max(0.0, t_last - t_at_max)
            slope_ratio = float(s2 / max(max_slope, 1e-4))
        else:
            max_slope, t_at_max, time_since_peak, slope_ratio = s2, t_last, 0.0, 1.0
    else:
        max_slope, t_at_max, time_since_peak, slope_ratio = s2, t_last, 0.0, 1.0

    feats = [
        t_last,
        p_now - 1.0,
        progress,
        s1,
        s2,
        s4,
        accel,
        area,
        max_slope,
        t_at_max,
        time_since_peak,
        np.clip(slope_ratio, -2.0, 2.0),
    ]

    if channel_mode == "rgb" and {"G_norm", "B_norm"}.issubset(sub.columns):
        g_sm = _causal_smooth(sub["G_norm"].to_numpy(dtype=float), t_rel, win_min=0.6)
        b_sm = _causal_smooth(sub["B_norm"].to_numpy(dtype=float), t_rel, win_min=0.6)
        feats.extend(
            [
                float(g_sm[-1] - 1.0),
                _causal_slope(t_rel, g_sm, 2.0),
                float(b_sm[-1] - 1.0),
                _causal_slope(t_rel, b_sm, 2.0),
                float(sub["RG_ratio"].iloc[-1] - 1.0),
            ]
        )

    return np.asarray(feats, dtype=float)


class ShrinkingIntervalCalibrator:
    """Calibrador causal de intervalo provável que encolhe com o tempo restante previsto.

    Usa resíduos out-of-fold `(rem_hat, abs_err)` do conjunto de treino para ajustar
    uma envoltória linear monotônica `half_width(rem_hat) = max(w_min, a + b * rem_hat)`
    escalada conformalmente para atingir a cobertura nominal (ex.: 80%).
    """

    def __init__(self, target_coverage: float = 0.80, min_half_width: float = 0.5):
        self.target_coverage = target_coverage
        self.min_half_width = min_half_width
        self.a = 1.0
        self.b = 0.15
        self.scale = 1.0

    def fit(self, rem_hats: np.ndarray, abs_errors: np.ndarray) -> None:
        if len(rem_hats) < 5:
            self.a = 1.5
            self.b = 0.15
            self.scale = 1.0
            return
        r = np.maximum(0.0, np.asarray(rem_hats, dtype=float))
        e = np.maximum(0.0, np.asarray(abs_errors, dtype=float))

        # Ajuste linear não-negativo da dispersão de erro em função do tempo restante previsto
        if np.std(r) > 0.5:
            slope, intercept = np.polyfit(r, e, 1)
            self.b = float(max(0.03, slope))
            self.a = float(max(self.min_half_width, intercept))
        else:
            self.b = 0.05
            self.a = float(max(self.min_half_width, np.median(e)))

        base_w = np.maximum(self.min_half_width, self.a + self.b * r)
        ratios = e / base_w
        # Quantil conformal finito: ceil((n+1)*alpha)/n
        n = len(ratios)
        q_level = min(1.0, np.ceil((n + 1) * self.target_coverage) / n)
        self.scale = float(max(0.5, np.quantile(ratios, q_level)))

    def half_width(self, rem_hat: float) -> float:
        rem = max(0.0, float(rem_hat))
        return float(max(self.min_half_width, self.scale * (self.a + self.b * rem)))


class BaseCutPredictor:
    """Classe base para previsores causais com suporte nativo a intervalo provável dinâmico."""

    name: str = "Base"

    def __init__(self, channel_mode: str = "rgb", target_coverage: float = 0.80):
        self.channel_mode = channel_mode
        self.target_coverage = target_coverage
        self.calibrator = ShrinkingIntervalCalibrator(target_coverage=target_coverage)
        self.median_cut_rel = 25.0
        self.primary_target = 1.90
        self.primary_sign = 1.0

    def _fit_core(self, train_trials: list[Trial]) -> None:
        raise NotImplementedError

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        """Retorna (point_rel_min, alarm_triggered) na escala `t_rel`."""
        raise NotImplementedError

    def _compute_training_stats(self, train_trials: list[Trial]) -> None:
        cuts_rel = []
        p_cuts = []
        for tr in train_trials:
            sub, info = preprocess_prefix_causal(tr.df, has_rgb=tr.has_rgb)
            t_rel_cut = float(tr.cut_min - info["t_plate"])
            cuts_rel.append(t_rel_cut)
            col = "R_norm" if (self.channel_mode == "rgb" and "R_norm" in sub.columns) else "B_norm"
            idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            p_cuts.append(float(sub.loc[idx, col]))
        self.median_cut_rel = float(np.median(cuts_rel)) if cuts_rel else 25.0
        self.primary_target = float(np.median(p_cuts)) if p_cuts else 1.15
        self.primary_sign = 1.0 if self.primary_target >= 1.0 else -1.0

    def fit(self, train_trials: list[Trial], calibrate_intervals: bool = True) -> "BaseCutPredictor":
        self._compute_training_stats(train_trials)
        self._fit_core(train_trials)

        if calibrate_intervals and len(train_trials) >= 3:
            rem_hats, abs_errs = [], []
            # Calibração out-of-fold interna (LOO se <= 9 ensaios; 5-fold se > 9)
            n_tr = len(train_trials)
            if n_tr <= 9:
                folds = [[i] for i in range(n_tr)]
            else:
                k = 5
                folds = [list(range(f, n_tr, k)) for f in range(k)]

            for val_idx in folds:
                val_set = set(val_idx)
                inner_train = [t for j, t in enumerate(train_trials) if j not in val_set]
                clone = self._fresh_clone()
                clone.fit(inner_train, calibrate_intervals=False)
                for idx_v in val_idx:
                    val_tr = train_trials[idx_v]
                    sub_v, info_v = preprocess_prefix_causal(val_tr.df, has_rgb=val_tr.has_rgb)
                    t_arr_v = sub_v["time_min"].to_numpy(dtype=float)
                    t_start = max(float(val_tr.df["time_min"].iloc[0]) + 4.0, float(info_v["t_plate"]) + 1.5)
                    for t_q in np.arange(t_start, val_tr.cut_min + 1e-6, 2.0):
                        end_i = int(np.searchsorted(t_arr_v, t_q, side="right"))
                        if end_i < 5:
                            continue
                        fc = clone.predict_preprocessed(sub_v.iloc[:end_i], info_v)
                        rem_hats.append(max(0.0, fc.point_min - t_q))
                        abs_errs.append(abs(val_tr.cut_min - fc.point_min))
            self.calibrator.fit(np.asarray(rem_hats), np.asarray(abs_errs))
        return self

    def _fresh_clone(self) -> "BaseCutPredictor":
        return self.__class__(channel_mode=self.channel_mode, target_coverage=self.target_coverage)

    def predict_preprocessed(self, sub: pd.DataFrame, info: dict[str, float]) -> CutForecast:
        t_now = float(sub["time_min"].iloc[-1])
        t_plate = float(info["t_plate"])
        t_rel_now = float(t_now - t_plate)

        point_rel, alarm = self._predict_point_core(sub, info)
        point_min = float(t_plate + point_rel)
        if point_min <= t_now:
            alarm = True
        rem_hat = max(0.0, point_min - t_now)
        hw = self.calibrator.half_width(rem_hat)
        low_min = max(t_now, point_min - hw) if not alarm else max(t_plate, point_min - hw)
        high_min = point_min + hw
        return CutForecast(
            t_now=t_now,
            t_rel_now=t_rel_now,
            point_min=point_min,
            low_min=float(low_min),
            high_min=float(high_min),
            alarm_triggered=bool(alarm),
        )

    def predict_prefix(self, prefix: pd.DataFrame, has_rgb: bool = True) -> CutForecast:
        sub, info = preprocess_prefix_causal(prefix, has_rgb=has_rgb)
        return self.predict_preprocessed(sub, info)


class FixedClockPredictor(BaseCutPredictor):
    """Baseline 1: Relógio fixo (mediana dos tempos de corte do treino)."""

    name = "Relogio_Fixo"

    def _fit_core(self, train_trials: list[Trial]) -> None:
        pass

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t_rel_now = float(sub["t_rel"].iloc[-1])
        return self.median_cut_rel, (t_rel_now >= self.median_cut_rel)


class PesquisaNov18BlueRidge(BaseCutPredictor):
    """Baseline 2: Reprodução fiel do melhor candidato de PesquisaCoalhada18Nov (Ridge em Blue)."""

    name = "Baseline_Nov18_BlueRidge"

    def __init__(self, channel_mode: str = "blue", target_coverage: float = 0.80):
        super().__init__(channel_mode="blue", target_coverage=target_coverage)
        self.model = None
        self.hist_med = 25.0

    def _signature(self, df: pd.DataFrame) -> list[float]:
        data = df.drop_duplicates("time_min")
        times = data["time_min"].to_numpy(dtype=float)
        blue = data["blue"].to_numpy(dtype=float)
        mask = (times >= 2.0) & (times < 4.0)
        baseline = float(np.median(blue[mask])) if mask.any() else float(np.median(blue[: min(5, len(blue))]))
        baseline = baseline if baseline > 1e-6 else 1.0
        rel = np.log(np.clip(blue, 1e-3, None) / baseline)
        recent = times >= times[-1] - 2.0
        slope = float(np.polyfit(times[recent], rel[recent], 1)[0]) if recent.sum() >= 2 else 0.0
        return [
            *[float(np.interp(m, times, rel)) for m in (4.0, 6.0, 8.0, 10.0, 12.0)],
            float(times[-1]),
            float(rel[-1]),
            slope,
        ]

    def _fit_core(self, train_trials: list[Trial]) -> None:
        x, y = [], []
        for tr in train_trials:
            # Usa prefixo até o corte (como no repositório original)
            pref = tr.df.loc[tr.df["time_min"] <= tr.cut_min]
            if len(pref) < 5:
                continue
            x.append(self._signature(pref))
            y.append(float(tr.cut_min))
        self.hist_med = float(np.median(y)) if y else 25.0
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
        self.model.fit(x, y)

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        # Mantém compatibilidade com a interface usando `sub`
        sig = self._signature(sub)
        pred_log = 0.9 * float(self.model.predict([sig])[0]) + 0.1 * self.hist_med
        pred_rel = pred_log - info["t_plate"]
        t_rel_now = float(sub["t_rel"].iloc[-1])
        return pred_rel, (pred_rel <= t_rel_now)


class OpticalThresholdKinematic(BaseCutPredictor):
    """Limiar físico causal em R/R0 (ou B/B0 em Blue-only) com extrapolação cinemática."""

    name = "Limiar_Optico_Cinematico"

    def __init__(self, channel_mode: str = "rgb", target_coverage: float = 0.80):
        super().__init__(channel_mode=channel_mode, target_coverage=target_coverage)
        self.min_slope = 0.015
        self.median_slope_near_cut = 0.05

    def _fit_core(self, train_trials: list[Trial]) -> None:
        slopes = []
        col = "R_norm" if self.channel_mode == "rgb" else "B_norm"
        for tr in train_trials:
            sub, info = preprocess_prefix_causal(tr.df, has_rgb=tr.has_rgb)
            if col not in sub.columns:
                col_use = "B_norm"
            else:
                col_use = col
            t_rel = sub["t_rel"].to_numpy(dtype=float)
            y_sm = _causal_smooth(sub[col_use].to_numpy(dtype=float), t_rel, win_min=0.8)
            t_rel_cut = tr.cut_min - info["t_plate"]
            m = (t_rel >= t_rel_cut - 6.0) & (t_rel <= t_rel_cut)
            if m.sum() >= 3:
                sl = _causal_slope(t_rel[m], y_sm[m], 6.0) * self.primary_sign
                if sl > 1e-4:
                    slopes.append(sl)
        if slopes:
            self.median_slope_near_cut = float(np.median(slopes))
            self.min_slope = float(max(1e-4, 0.35 * self.median_slope_near_cut))

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        col = "R_norm" if (self.channel_mode == "rgb" and "R_norm" in sub.columns) else "B_norm"
        t_rel = sub["t_rel"].to_numpy(dtype=float)
        t_now = float(t_rel[-1])
        y_sm = _causal_smooth(sub[col].to_numpy(dtype=float), t_rel, win_min=0.6)
        y_now = float(y_sm[-1])

        gap = self.primary_sign * (self.primary_target - y_now)
        total_span = max(abs(self.primary_target - 1.0), 0.05)
        progress = float(np.clip(1.0 - gap / total_span, 0.0, 1.5))

        # Gatilho físico sustentado: cruzou o limiar óptico
        if gap <= 0.0:
            return t_now, True

        # Durante a fase lag (progresso < 15%), confia majoritariamente no prior temporal;
        # conforme o sinal sobe, transita suavemente para extrapolação cinemática local.
        slope_2m = _causal_slope(t_rel, y_sm, 2.5) * self.primary_sign
        slope_eff = max(slope_2m, self.min_slope)
        rem_kin = float(np.clip(gap / slope_eff, 0.0, 25.0))
        pred_kin = t_now + rem_kin

        # Peso suave baseado no progresso óptico observado (0 na fase plana -> 1 perto do corte)
        w_kin = float(np.clip((progress - 0.15) / 0.55, 0.0, 1.0))
        if slope_2m <= 0.15 * self.min_slope:
            w_kin *= 0.25

        pred_prior = max(t_now + 0.5, self.median_cut_rel)
        pred_rel = w_kin * pred_kin + (1.0 - w_kin) * pred_prior
        return float(pred_rel), False


class KineticInflectionPredictor(BaseCutPredictor):
    """Modelo físico Payne & Castillo causal: detecta t_max (pico da derivada) -> t_cut = t_max + delta."""

    name = "Cinetico_Inflexao_Causal"

    def __init__(self, channel_mode: str = "rgb", target_coverage: float = 0.80):
        super().__init__(channel_mode=channel_mode, target_coverage=target_coverage)
        self.median_delta = 8.0
        self.min_peak_slope = 0.01

    def _find_peak_causal(self, t_rel: np.ndarray, y_sm: np.ndarray) -> tuple[bool, float, float]:
        if len(t_rel) < 8 or t_rel[-1] < 6.0:
            return False, 0.0, 0.0
        grid_t = np.arange(max(1.0, t_rel[0]), t_rel[-1] + 1e-6, 0.5)
        if len(grid_t) < 6:
            return False, 0.0, 0.0
        grid_y = np.interp(grid_t, t_rel, y_sm)
        # Derivada suavizada em janela de 2 min (4 passos de 0.5 min)
        dy = (grid_y[4:] - grid_y[:-4]) / (grid_t[4:] - grid_t[:-4]) * self.primary_sign
        t_dy = grid_t[4:]
        best_i = int(np.argmax(dy))
        peak_val = float(dy[best_i])
        t_peak = float(t_dy[best_i])
        # Confirmação causal de que o pico já ficou para trás (>= 1.5 min atrás e queda de 15%)
        passed = (
            peak_val >= self.min_peak_slope
            and (t_dy[-1] - t_peak) >= 1.5
            and dy[-1] <= 0.85 * peak_val
        )
        return passed, t_peak, peak_val

    def _fit_core(self, train_trials: list[Trial]) -> None:
        col = "R_norm" if self.channel_mode == "rgb" else "B_norm"
        deltas, peaks = [], []
        for tr in train_trials:
            sub, info = preprocess_prefix_causal(tr.df, has_rgb=tr.has_rgb)
            col_use = col if col in sub.columns else "B_norm"
            t_rel = sub["t_rel"].to_numpy(dtype=float)
            t_rel_cut = tr.cut_min - info["t_plate"]
            m = t_rel <= t_rel_cut
            y_sm = _causal_smooth(sub.loc[m, col_use].to_numpy(dtype=float), t_rel[m], win_min=0.8)
            passed, t_peak, peak_val = self._find_peak_causal(t_rel[m], y_sm)
            if peak_val > 1e-4:
                peaks.append(peak_val)
                if passed and t_rel_cut > t_peak:
                    deltas.append(t_rel_cut - t_peak)
        if peaks:
            self.min_peak_slope = float(0.3 * np.median(peaks))
        if deltas:
            self.median_delta = float(np.median(deltas))

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        col = "R_norm" if (self.channel_mode == "rgb" and "R_norm" in sub.columns) else "B_norm"
        t_rel = sub["t_rel"].to_numpy(dtype=float)
        t_now = float(t_rel[-1])
        y_sm = _causal_smooth(sub[col].to_numpy(dtype=float), t_rel, win_min=0.8)
        passed, t_peak, _ = self._find_peak_causal(t_rel, y_sm)
        if passed:
            pred_rel = t_peak + self.median_delta
            return float(pred_rel), (pred_rel <= t_now)
        return float(max(t_now + 0.5, self.median_cut_rel)), False


class MultiChannelCausalML(BaseCutPredictor):
    """Regressão regularizada (Ridge ou Huber) em múltiplos horizontes causais prevendo tempo restante."""

    def __init__(
        self,
        estimator: str = "huber",
        channel_mode: str = "rgb",
        target_coverage: float = 0.80,
    ):
        super().__init__(channel_mode=channel_mode, target_coverage=target_coverage)
        self.estimator = estimator
        self.name = f"ML_Causal_{estimator.capitalize()}_{channel_mode.upper()}"
        self.model = None

    def _fresh_clone(self) -> "MultiChannelCausalML":
        return MultiChannelCausalML(
            estimator=self.estimator,
            channel_mode=self.channel_mode,
            target_coverage=self.target_coverage,
        )

    def _fit_core(self, train_trials: list[Trial]) -> None:
        x_rows, y_rows = [], []
        for tr in train_trials:
            sub, info = preprocess_prefix_causal(tr.df, has_rgb=tr.has_rgb)
            t_rel_cut = float(tr.cut_min - info["t_plate"])
            t_rel_arr = sub["t_rel"].to_numpy(dtype=float)
            # Amostrar prefixos causais a cada 1.0 min de 4 min até o corte
            for t_q in np.arange(4.0, t_rel_cut + 1e-6, 1.0):
                pref_sub = sub.loc[t_rel_arr <= t_q]
                if len(pref_sub) < 5:
                    continue
                feats = _extract_causal_features(
                    pref_sub, self.channel_mode, self.primary_target, self.primary_sign
                )
                x_rows.append(feats)
                y_rows.append(max(0.0, t_rel_cut - float(pref_sub["t_rel"].iloc[-1])))

        x = np.asarray(x_rows, dtype=float)
        y = np.asarray(y_rows, dtype=float)
        if self.estimator == "huber":
            reg = HuberRegressor(alpha=5.0, max_iter=1000)
        else:
            reg = Ridge(alpha=15.0)
        self.model = make_pipeline(StandardScaler(), reg)
        self.model.fit(x, y)

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        t_now = float(sub["t_rel"].iloc[-1])
        feats = _extract_causal_features(sub, self.channel_mode, self.primary_target, self.primary_sign)
        rem_hat = float(self.model.predict([feats])[0])
        pred_rel = t_now + max(0.0, rem_hat)
        return pred_rel, (rem_hat <= 0.0)


class HybridThresholdML(BaseCutPredictor):
    """Híbrido causal: ML multi-canal no início/meio + fusão suave com Limiar Óptico perto do corte."""

    name = "Hibrido_Limiar_ML"

    def __init__(self, channel_mode: str = "rgb", target_coverage: float = 0.80):
        super().__init__(channel_mode=channel_mode, target_coverage=target_coverage)
        self.ml = MultiChannelCausalML(estimator="huber", channel_mode=channel_mode, target_coverage=target_coverage)
        self.thresh = OpticalThresholdKinematic(channel_mode=channel_mode, target_coverage=target_coverage)

    def _fit_core(self, train_trials: list[Trial]) -> None:
        self.ml.fit(train_trials, calibrate_intervals=False)
        self.thresh.fit(train_trials, calibrate_intervals=False)

    def _predict_point_core(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        p_ml, _ = self.ml._predict_point_core(sub, info)
        p_th, alarm_th = self.thresh._predict_point_core(sub, info)

        col = "R_norm" if (self.channel_mode == "rgb" and "R_norm" in sub.columns) else "B_norm"
        t_rel = sub["t_rel"].to_numpy(dtype=float)
        y_sm = _causal_smooth(sub[col].to_numpy(dtype=float), t_rel, win_min=0.6)
        progress = float(
            np.clip(
                self.primary_sign * (y_sm[-1] - 1.0) / max(abs(self.primary_target - 1.0), 0.05),
                0.0,
                1.5,
            )
        )
        # Quanto mais próximo do limiar físico (progress -> 1.0), maior o peso do limiar óptico
        w_th = float(np.clip((progress - 0.35) / 0.50, 0.15, 0.85))
        if alarm_th:
            return float(t_rel[-1]), True
        pred_rel = w_th * p_th + (1.0 - w_th) * p_ml
        return float(pred_rel), (pred_rel <= float(t_rel[-1]))
