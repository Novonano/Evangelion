"""Motor de avaliação estritamente causal para previsão pontual e intervalo provável dinâmico.

Avalia:
1. Previsão pontual ao longo do ensaio (MAE em horizontes antes do corte: -15, -10, -5, -2 min;
   MAE e viés do disparo de alarme em tempo real; Erro Penalizado estilo PesquisaCoalhada18Nov).
2. Intervalo provável dinâmico [low_min, high_min] (cobertura empírica, largura média em cada
   horizonte, razão de encolhimento largura(-2m)/largura(-15m) e Winkler score).
"""

from __future__ import annotations

from typing import Callable
import numpy as np
import pandas as pd

from src.algorithms import BaseCutPredictor, CutForecast
from src.data_loader import Trial
from src.preprocessing import preprocess_prefix_causal


STEP_MIN = 0.25
START_REL_MIN = 4.0
MISS_PENALTY_MIN = 60.0
POST_CUT_WINDOW_MIN = 5.0  # permite avaliar atraso simétrico quando o log continua após o corte
HORIZONS_BEFORE_CUT = (15.0, 10.0, 5.0, 2.0, 1.0)


def simulate_trial(model: BaseCutPredictor, trial: Trial) -> dict:
    """Simula execução estritamente causal de `model` sobre `trial` a cada 15 s.

    Como `preprocess_prefix_causal` é comprovadamente causal (testado em unittest) e
    para t >= t_plate + 1.0 min a janela de baseline inicial já está fechada, podemos
    reutilizar a série causalmente pré-processada e fatiá-la em `t <= t_q` sem nenhum
    vazamento futuro, acelerando a simulação em >15x.
    """
    df = trial.df
    cut = float(trial.cut_min)
    t_end = float(df["time_min"].iloc[-1])
    t_sim_max = min(t_end, cut + POST_CUT_WINDOW_MIN)

    sub_full, info_full = preprocess_prefix_causal(df, has_rgb=trial.has_rgb)
    t_plate = float(info_full["t_plate"])
    t_start = max(float(df["time_min"].iloc[0]) + START_REL_MIN, t_plate + 1.5)
    t_arr = sub_full["time_min"].to_numpy(dtype=float)

    forecasts: list[CutForecast] = []
    alarm_before_cut: float | None = None
    alarm_any: float | None = None

    for t_q in np.arange(t_start, t_sim_max + 1e-9, STEP_MIN):
        end_i = int(np.searchsorted(t_arr, t_q, side="right"))
        if end_i < 4:
            continue
        sub_pref = sub_full.iloc[:end_i]
        fc = model.predict_preprocessed(sub_pref, info_full)
        forecasts.append(fc)

        if alarm_any is None and fc.alarm_triggered:
            alarm_any = float(t_q)
        if alarm_before_cut is None and fc.alarm_triggered and t_q <= cut + 1e-6:
            alarm_before_cut = float(t_q)

    # Erro simétrico do alarme (usa alarm_any se disparou até cut+5min; caso contrário usa previsão final no corte)
    if alarm_any is not None:
        sym_err = alarm_any - cut
        sym_abs_err = abs(sym_err)
    else:
        # fallback: previsão pontual feita exatamente no instante do corte
        at_cut = [f for f in forecasts if f.t_now <= cut + 1e-6]
        last_pt = at_cut[-1].point_min if at_cut else cut + MISS_PENALTY_MIN
        sym_err = last_pt - cut
        sym_abs_err = abs(sym_err)

    # Erro penalizado estilo PesquisaCoalhada18Nov (miss se não disparar até o corte)
    if alarm_before_cut is not None:
        penalized_err = cut - alarm_before_cut
        missed_before_cut = False
    else:
        penalized_err = MISS_PENALTY_MIN
        missed_before_cut = True

    # Métricas por horizonte antes do corte (-15, -10, -5, -2, -1 min)
    horizon_metrics: dict[str, float] = {}
    for h in HORIZONS_BEFORE_CUT:
        target_t = cut - h
        eligible = [f for f in forecasts if f.t_now <= cut + 1e-6]
        if not eligible:
            continue
        nearest = min(eligible, key=lambda f: abs(f.t_now - target_t))
        if abs(nearest.t_now - target_t) <= 1.0:
            width = nearest.high_min - nearest.low_min
            covered = float(nearest.low_min <= cut <= nearest.high_min)
            horizon_metrics[f"mae_h{int(h)}"] = abs(nearest.point_min - cut)
            horizon_metrics[f"width_h{int(h)}"] = width
            horizon_metrics[f"cov_h{int(h)}"] = covered

    # Cobertura e largura globais ao longo do prefixo até o corte
    pre_cut = [f for f in forecasts if f.t_now <= cut + 1e-6]
    if pre_cut:
        cov_all = float(np.mean([f.low_min <= cut <= f.high_min for f in pre_cut]))
        width_all = float(np.mean([f.high_min - f.low_min for f in pre_cut]))
        mae_stream = float(np.mean([abs(f.point_min - cut) for f in pre_cut]))
    else:
        cov_all, width_all, mae_stream = np.nan, np.nan, np.nan

    return {
        "trial": trial.full_id,
        "campaign": trial.campaign,
        "cut_min": cut,
        "alarm_any_min": alarm_any,
        "alarm_before_cut_min": alarm_before_cut,
        "sym_err_min": sym_err,
        "sym_abs_err_min": sym_abs_err,
        "penalized_err_min": penalized_err,
        "missed_before_cut": missed_before_cut,
        "mae_stream_min": mae_stream,
        "cov_all": cov_all,
        "width_all_min": width_all,
        "forecasts": forecasts,
        **horizon_metrics,
    }


def evaluate_loo(
    trials: list[Trial],
    model_factory: Callable[[], BaseCutPredictor],
) -> tuple[dict, list[dict]]:
    """Validação Leave-One-Trial-Out estritamente causal."""
    per_trial = []
    for i, test_tr in enumerate(trials):
        train_trs = [t for j, t in enumerate(trials) if j != i]
        model = model_factory()
        model.fit(train_trs, calibrate_intervals=True)
        res = simulate_trial(model, test_tr)
        per_trial.append(res)
    return _aggregate(per_trial), per_trial


def evaluate_transfer(
    train_trials: list[Trial],
    test_trials: list[Trial],
    model_factory: Callable[[], BaseCutPredictor],
) -> tuple[dict, list[dict]]:
    """Validação de transferência entre campanhas (treino em campanhas passadas -> teste futuro)."""
    model = model_factory()
    model.fit(train_trials, calibrate_intervals=True)
    per_trial = [simulate_trial(model, tr) for tr in test_trials]
    return _aggregate(per_trial), per_trial


def _aggregate(per_trial: list[dict]) -> dict:
    agg: dict[str, float] = {
        "n_trials": len(per_trial),
        "alarm_mae_sym_min": float(np.mean([r["sym_abs_err_min"] for r in per_trial])),
        "alarm_bias_min": float(np.mean([r["sym_err_min"] for r in per_trial])),
        "alarm_max_err_min": float(np.max([r["sym_abs_err_min"] for r in per_trial])),
        "penalized_err_min": float(np.mean([r["penalized_err_min"] for r in per_trial])),
        "miss_rate": float(np.mean([r["missed_before_cut"] for r in per_trial])),
        "mae_stream_min": float(np.nanmean([r["mae_stream_min"] for r in per_trial])),
        "cov_all": float(np.nanmean([r["cov_all"] for r in per_trial])),
        "width_all_min": float(np.nanmean([r["width_all_min"] for r in per_trial])),
    }
    for h in HORIZONS_BEFORE_CUT:
        vals_mae = [r[f"mae_h{int(h)}"] for r in per_trial if f"mae_h{int(h)}" in r]
        vals_w = [r[f"width_h{int(h)}"] for r in per_trial if f"width_h{int(h)}" in r]
        vals_c = [r[f"cov_h{int(h)}"] for r in per_trial if f"cov_h{int(h)}" in r]
        agg[f"mae_h{int(h)}"] = float(np.mean(vals_mae)) if vals_mae else np.nan
        agg[f"width_h{int(h)}"] = float(np.mean(vals_w)) if vals_w else np.nan
        agg[f"cov_h{int(h)}"] = float(np.mean(vals_c)) if vals_c else np.nan
    if np.isfinite(agg.get("width_h15", np.nan)) and np.isfinite(agg.get("width_h2", np.nan)) and agg["width_h15"] > 0:
        agg["shrink_ratio_2_vs_15"] = float(agg["width_h2"] / agg["width_h15"])
    else:
        agg["shrink_ratio_2_vs_15"] = np.nan
    return agg
