"""Etapa 1: Diagnóstico Automático da Receita (Recipe Profiler).

Analisa as `n` séries recebidas (5 a 20) antes do treinamento para extrair:
  - Canal primário ótimo (maior razão contraste/CV no corte)
  - Melhor janela de baseline inicial ([0.5, 1.5] vs [1.0, 3.0])
  - Detecção de anotação quantizada (ex.: múltiplos de 5 min), outliers e dias/lotes
  - Variabilidade do corte e da fase lag (`cv_onset`)
  - Alertas operacionais transparentes
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from evangelion.io_loader import SeriesTrial
from evangelion.preprocessing import PrepSpec, preprocess_series_causal


@dataclass
class RecipeProfile:
    n_trials: int
    available_channels: tuple[str, ...]
    primary_channel: str
    primary_sign: float
    primary_gain_at_cut: float
    primary_cv_at_cut_pct: float
    best_baseline_window: tuple[float, float]
    cut_mean_rel: float
    cut_std_rel: float
    cut_min_rel: float
    cut_max_rel: float
    n_days: int
    days_list: tuple[str, ...]
    validation_mode: str            # "LODO" | "LODO+LOO" | "LOO"
    quantization_step_min: float    # ex.: 5.0 se tudo múltiplo de 5 min, 1.0 se inteiro
    outlier_trials: list[str]
    onset_cv_pct: float
    use_onset_candidates: bool
    warnings: list[str] = field(default_factory=list)
    channel_scores: dict[str, dict[str, float]] = field(default_factory=dict)


def _detect_quantization(cuts: list[float]) -> float:
    arr = np.asarray(cuts, dtype=float)
    if len(arr) < 4:
        return 0.0
    # Checar se >= 80% estão a <= 0.15 min de múltiplos de 5 min
    if np.mean(np.abs(arr - np.round(arr / 5.0) * 5.0) <= 0.15) >= 0.80:
        return 5.0
    if np.mean(np.abs(arr - np.round(arr)) <= 0.05) >= 0.85:
        return 1.0
    return 0.0


def profile_recipe(trials: list[SeriesTrial]) -> RecipeProfile:
    """Audita as séries de uma receita e constrói seu RecipeProfile."""
    n = len(trials)
    common_channels = tuple(
        ch for ch in ("red", "green", "blue") if all(ch in tr.channels for tr in trials)
    )
    if not common_channels:
        common_channels = ("blue",)

    # 1. Avaliar cada canal comum com baseline [0.5, 1.5] para escolher o canal primário
    ch_scores: dict[str, dict[str, float]] = {}
    best_ch = common_channels[0]
    best_score = -1.0

    for ch in common_channels:
        spec = PrepSpec(name="probe", primary_channel=ch, baseline_window=(0.5, 1.5), norm_mode="ratio", smoother="sma_0.8")
        vals_at_cut, noise_levels = [], []
        for tr in trials:
            sub, _ = preprocess_series_causal(tr.df, spec)
            idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            vals_at_cut.append(float(sub.loc[idx, f"{ch}_norm"]))
            early = sub.loc[sub["t_rel"] <= 3.0, f"{ch}_norm"]
            if len(early) >= 3:
                noise_levels.append(float(early.std()))
        mean_v = float(np.mean(vals_at_cut))
        std_v = float(np.std(vals_at_cut))
        gain = abs(mean_v - 1.0)
        cv_pct = float(std_v / max(abs(mean_v), 1e-4) * 100.0)
        noise = float(np.median(noise_levels)) if noise_levels else 0.01
        snr = gain / max(noise, 0.005)
        # Score privilegia alto ganho físico/SNR e baixo CV no corte
        score = (gain * np.log1p(snr)) / max(cv_pct, 0.5)
        ch_scores[ch] = {"mean_at_cut": mean_v, "std_at_cut": std_v, "gain": gain, "cv_pct": cv_pct, "snr": snr, "score": score}
        if score > best_score:
            best_score = score
            best_ch = ch

    # 2. Comparar janelas de baseline [0.5, 1.5] vs [1.0, 3.0] no canal primário
    best_bw = (0.5, 1.5)
    best_bw_cv = np.inf
    cuts_rel: list[float] = []
    vals_best: list[float] = []
    onsets: list[float] = []

    for bw in ((0.5, 1.5), (1.0, 3.0)):
        spec = PrepSpec(name="bw_probe", primary_channel=best_ch, baseline_window=bw, norm_mode="ratio", smoother="sma_0.8")
        v_cuts = []
        for tr in trials:
            sub, _ = preprocess_series_causal(tr.df, spec)
            idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            v_cuts.append(float(sub.loc[idx, "P_norm"]))
        cv = float(np.std(v_cuts) / max(abs(np.mean(v_cuts)), 1e-4) * 100.0)
        # Preferência leve por [0.5, 1.5] salvo se [1.0, 3.0] reduzir CV em > 0.3 ponto percentual
        penalty = 0.0 if bw == (0.5, 1.5) else 0.3
        if cv + penalty < best_bw_cv:
            best_bw_cv = cv + penalty
            best_bw = bw

    # 3. Extrair estatísticas finais no canal primário + melhor baseline
    spec_final = PrepSpec(name="final_probe", primary_channel=best_ch, baseline_window=best_bw, norm_mode="ratio", smoother="sma_0.8")
    p_sign = 1.0 if ch_scores[best_ch]["mean_at_cut"] >= 1.0 else -1.0
    p_gain = ch_scores[best_ch]["gain"]
    onset_thr = 1.0 + p_sign * max(0.03, 0.10 * p_gain)

    for tr in trials:
        sub, info = preprocess_series_causal(tr.df, spec_final)
        t_rel_cut = float(tr.cut_min - info["t_plate"])
        cuts_rel.append(t_rel_cut)
        idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
        vals_best.append(float(sub.loc[idx, "P_norm"]))
        t_arr = sub["t_rel"].to_numpy(dtype=float)
        p_arr = sub["P_norm"].to_numpy(dtype=float)
        m_on = (t_arr >= best_bw[1]) & ((p_arr >= onset_thr) if p_sign > 0 else (p_arr <= onset_thr))
        if m_on.any():
            onsets.append(float(t_arr[m_on][0]))

    # Outliers (MAD > 3 no tempo de corte ou em P_norm no corte)
    med_c, med_v = float(np.median(cuts_rel)), float(np.median(vals_best))
    mad_c = max(0.5, float(np.median(np.abs(np.asarray(cuts_rel) - med_c))) * 1.4826)
    mad_v = max(0.02, float(np.median(np.abs(np.asarray(vals_best) - med_v))) * 1.4826)
    outliers = [
        tr.trial_id
        for tr, c, v in zip(trials, cuts_rel, vals_best)
        if abs(c - med_c) > 3.2 * mad_c or abs(v - med_v) > 3.2 * mad_v
    ]

    days = sorted({tr.day_id for tr in trials if tr.day_id})
    n_days = len(days)
    if n_days >= 3 and n >= 12:
        val_mode = "LODO"
    elif n_days >= 2 and n >= 6:
        val_mode = "LODO+LOO"
    else:
        val_mode = "LOO"

    q_step = _detect_quantization([tr.cut_min for tr in trials])
    cut_std = float(np.std(cuts_rel))
    onset_cv = float(np.std(onsets) / max(np.mean(onsets), 1e-4) * 100.0) if len(onsets) >= 3 else 0.0
    use_onset = (n >= 8) and (onset_cv >= 20.0 or cut_std >= 2.0)

    warns: list[str] = []
    if n < 5:
        warns.append(f"Apenas {n} séries disponíveis (recomendado: 5 a 20).")
    if q_step >= 5.0:
        warns.append("Anotação de corte parece quantizada de 5 em 5 min (ruído mínimo inevitável de ±2,5 min).")
    elif q_step >= 1.0:
        warns.append("Anotação de corte em minutos inteiros (resolução mínima de ±0,5 min).")
    if n_days <= 1:
        warns.append("Sem identificação de múltiplos dias/lotes: validação via LOO (validar depois em dia novo).")
    if outliers:
        warns.append(f"Possíveis ensaios outliers detectados: {', '.join(outliers)} (usando perda robusta Huber/mediana).")
    if cut_std < 1.2:
        warns.append(f"Baixa dispersão de corte (dp={cut_std:.2f} min): rigor extra para garantir ganho real sobre o Relógio Fixo.")

    return RecipeProfile(
        n_trials=n,
        available_channels=common_channels,
        primary_channel=best_ch,
        primary_sign=p_sign,
        primary_gain_at_cut=p_gain,
        primary_cv_at_cut_pct=float(np.std(vals_best) / max(abs(np.mean(vals_best)), 1e-4) * 100.0),
        best_baseline_window=best_bw,
        cut_mean_rel=float(np.mean(cuts_rel)),
        cut_std_rel=cut_std,
        cut_min_rel=float(np.min(cuts_rel)),
        cut_max_rel=float(np.max(cuts_rel)),
        n_days=n_days,
        days_list=tuple(days),
        validation_mode=val_mode,
        quantization_step_min=q_step,
        outlier_trials=outliers,
        onset_cv_pct=onset_cv,
        use_onset_candidates=use_onset,
        warnings=warns,
        channel_scores=ch_scores,
    )
