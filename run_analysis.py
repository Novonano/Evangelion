"""Orquestrador principal da análise e benchmark causal de previsão do ponto de corte."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.algorithms import (
    FixedClockPredictor,
    HybridThresholdML,
    KineticInflectionPredictor,
    MultiChannelCausalML,
    OpticalThresholdKinematic,
    PesquisaNov18BlueRidge,
)
from src.data_loader import ROOT, load_all_campaigns
from src.eda import run_eda
from src.evaluation import evaluate_loo, evaluate_transfer


OUT_RESULTS = ROOT / "output" / "results"
OUT_PLOTS = ROOT / "output" / "plots"


def _rgb_models():
    return [
        ("Relogio_Fixo", lambda: FixedClockPredictor(channel_mode="rgb")),
        ("Baseline_Nov18_BlueRidge", lambda: PesquisaNov18BlueRidge()),
        ("Limiar_Optico_Red", lambda: OpticalThresholdKinematic(channel_mode="rgb")),
        ("Cinetico_Inflexao_Red", lambda: KineticInflectionPredictor(channel_mode="rgb")),
        ("ML_Causal_Ridge_RGB", lambda: MultiChannelCausalML(estimator="ridge", channel_mode="rgb")),
        ("ML_Causal_Huber_RGB", lambda: MultiChannelCausalML(estimator="huber", channel_mode="rgb")),
        ("Hibrido_Limiar_ML_RGB", lambda: HybridThresholdML(channel_mode="rgb")),
    ]


def _blue_models():
    return [
        ("Relogio_Fixo", lambda: FixedClockPredictor(channel_mode="blue")),
        ("Baseline_Nov18_BlueRidge", lambda: PesquisaNov18BlueRidge()),
        ("Limiar_Optico_Blue", lambda: OpticalThresholdKinematic(channel_mode="blue")),
        ("Cinetico_Inflexao_Blue", lambda: KineticInflectionPredictor(channel_mode="blue")),
        ("ML_Causal_Huber_Blue", lambda: MultiChannelCausalML(estimator="huber", channel_mode="blue")),
        ("Hibrido_Limiar_ML_Blue", lambda: HybridThresholdML(channel_mode="blue")),
    ]


def plot_interval_trajectories(
    per_trial: list[dict],
    title: str,
    out_path: Path,
    max_panels: int = 8,
) -> None:
    """Plota evolução temporal da previsão pontual e do intervalo provável que encolhe."""
    items = per_trial[:max_panels]
    n = len(items)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.6 * rows), squeeze=False)

    for idx, item in enumerate(items):
        ax = axes[idx // cols][idx % cols]
        fcs = [f for f in item["forecasts"] if f.t_now <= item["cut_min"] + 1.0]
        if not fcs:
            continue
        t = np.array([f.t_now for f in fcs])
        pt = np.array([f.point_min for f in fcs])
        lo = np.array([f.low_min for f in fcs])
        hi = np.array([f.high_min for f in fcs])
        cut = item["cut_min"]

        ax.fill_between(t, lo, hi, color="#3b82f6", alpha=0.22, label="Intervalo provável (80%)")
        ax.plot(t, pt, color="#1d4ed8", linewidth=1.8, label="Previsão pontual")
        ax.axhline(cut, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Corte real ({cut:.1f}m)")
        ax.plot(t, t, color="gray", linestyle=":", linewidth=1.0, label="t = t_atual")
        if item["alarm_any_min"] is not None:
            ax.axvline(item["alarm_any_min"], color="#16a34a", linestyle="-.", linewidth=1.3,
                       label=f"Alarme ({item['alarm_any_min']:.1f}m)")
        ax.set_title(f"{item['trial']} | err={item['sym_err_min']:+.1f}m | cov={item['cov_all']*100:.0f}%", fontsize=9.5)
        ax.set_xlabel("Tempo decorrido (min)", fontsize=8.5)
        ax.set_ylabel("Corte previsto (min)", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right")

    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_benchmark_summary(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Gráfico comparativo de MAE de alarme e MAE contínuo nos cenários QY-31 principais."""
    key_scenarios = [
        "LOO_Dec2",
        "LOO_Nov18_9",
        "LOO_Nov18_7",
        "Transfer_Nov18_to_Dec2",
        "Transfer_Dec2_to_Nov18_9",
        "LOO_Nov18_Dec2_Pooled",
    ]
    sub = summary_df[summary_df["scenario"].isin(key_scenarios)].copy()
    if sub.empty:
        return

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, scen in zip(axes.flat, key_scenarios):
        s = sub[sub["scenario"] == scen].sort_values("alarm_mae_sym_min")
        y_pos = np.arange(len(s))
        ax.barh(y_pos - 0.18, s["alarm_mae_sym_min"], height=0.35, color="#2563eb", label="MAE Alarme (sim.)")
        ax.barh(y_pos + 0.18, s["mae_h5"].fillna(s["mae_stream_min"]), height=0.35, color="#f59e0b", label="MAE a -5 min")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(s["model"], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Erro Absoluto Médio (min)")
        ax.set_title(scen, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        if scen == key_scenarios[0]:
            ax.legend(fontsize=8)
    fig.suptitle("Comparação de Algoritmos Causais — Campanhas QY-31 (Nov18 & Dec2)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)

    print("1/3 Executando EDA...")
    run_eda()

    print("2/3 Carregando todas as campanhas...")
    camps = load_all_campaigns()
    nov18_9 = camps["Nov18"]
    nov18_7 = [t for t in nov18_9 if t.metadata.get("is_nov18_7", True)]
    dec2 = camps["Dec2"]
    oct30 = camps["Oct30"]
    sep23 = camps["Sep23"]
    sep9 = camps["Sep9"]

    all_rows = []
    trial_rows = []
    saved_trajectories: dict[str, list[dict]] = {}

    scenarios = [
        # --- Cenários QY-31 padronizado (RGB) ---
        ("LOO_Dec2", "loo", dec2, None, _rgb_models()),
        ("LOO_Nov18_9", "loo", nov18_9, None, _rgb_models()),
        ("LOO_Nov18_7", "loo", nov18_7, None, _rgb_models()),
        ("LOO_Oct30", "loo", oct30, None, _rgb_models()),
        ("LOO_Nov18_Dec2_Pooled", "loo", nov18_9 + dec2, None, _rgb_models()),
        ("Transfer_Nov18_to_Dec2", "transfer", nov18_9, dec2, _rgb_models()),
        ("Transfer_Nov18_7_to_Dec2", "transfer", nov18_7, dec2, _rgb_models()),
        ("Transfer_Dec2_to_Nov18_9", "transfer", dec2, nov18_9, _rgb_models()),
        ("Transfer_Dec2_to_Nov18_7", "transfer", dec2, nov18_7, _rgb_models()),
        # --- Cenários Blue-only / histórico completo ---
        ("LOO_Sep9_Blue", "loo", sep9, None, _blue_models()),
        ("LOO_Sep23_Blue", "loo", sep23, None, _blue_models()),
        ("Transfer_Sep9_Oct30_to_Nov18_9_Blue", "transfer", sep9 + oct30, nov18_9, _blue_models()),
        ("Transfer_Sep9_Oct30_to_Nov18_7_Blue", "transfer", sep9 + oct30, nov18_7, _blue_models()),
        ("Transfer_Sep9_Oct30_to_Dec2_Blue", "transfer", sep9 + oct30, dec2, _blue_models()),
    ]

    print(f"3/3 Rodando benchmark causal em {len(scenarios)} cenários...")
    for scen_name, mode, data_a, data_b, models in scenarios:
        print(f"  -> {scen_name} ({mode})...")
        for m_name, factory in models:
            if mode == "loo":
                agg, per_trial = evaluate_loo(data_a, factory)
            else:
                agg, per_trial = evaluate_transfer(data_a, data_b, factory)

            row = {"scenario": scen_name, "mode": mode, "model": m_name, **agg}
            all_rows.append(row)

            for pt in per_trial:
                trial_rows.append(
                    {
                        "scenario": scen_name,
                        "model": m_name,
                        "trial": pt["trial"],
                        "cut_min": pt["cut_min"],
                        "alarm_any_min": pt["alarm_any_min"],
                        "sym_err_min": pt["sym_err_min"],
                        "sym_abs_err_min": pt["sym_abs_err_min"],
                        "penalized_err_min": pt["penalized_err_min"],
                        "missed_before_cut": pt["missed_before_cut"],
                        "mae_stream_min": pt["mae_stream_min"],
                        "cov_all": pt["cov_all"],
                        "width_all_min": pt["width_all_min"],
                        "mae_h10": pt.get("mae_h10", np.nan),
                        "mae_h5": pt.get("mae_h5", np.nan),
                        "mae_h2": pt.get("mae_h2", np.nan),
                        "width_h15": pt.get("width_h15", np.nan),
                        "width_h10": pt.get("width_h10", np.nan),
                        "width_h5": pt.get("width_h5", np.nan),
                        "width_h2": pt.get("width_h2", np.nan),
                    }
                )

            # Salvar trajetórias-chave para gráficos de intervalos dinâmicos
            if (scen_name, m_name) in {
                ("Transfer_Nov18_to_Dec2", "Limiar_Optico_Red"),
                ("Transfer_Nov18_to_Dec2", "Hibrido_Limiar_ML_RGB"),
                ("LOO_Nov18_9", "Limiar_Optico_Red"),
                ("LOO_Nov18_9", "Hibrido_Limiar_ML_RGB"),
                ("LOO_Dec2", "Limiar_Optico_Red"),
                ("LOO_Oct30", "Limiar_Optico_Red"),
            }:
                saved_trajectories[f"{scen_name}__{m_name}"] = per_trial

    summary_df = pd.DataFrame(all_rows)
    trials_df = pd.DataFrame(trial_rows)
    summary_df.to_csv(OUT_RESULTS / "benchmark_summary.csv", index=False)
    trials_df.to_csv(OUT_RESULTS / "benchmark_per_trial.csv", index=False)

    # Gerar gráficos
    plot_benchmark_summary(summary_df, OUT_PLOTS / "benchmark_qy31_comparison.png")
    for key, per_trial in saved_trajectories.items():
        scen, mod = key.split("__")
        plot_interval_trajectories(
            per_trial,
            title=f"{scen} — {mod}: Previsão Pontual e Intervalo Provável Dinâmico",
            out_path=OUT_PLOTS / f"intervals_{key}.png",
            max_panels=9,
        )

    print("\n=== RESUMO PRINCIPAL (melhor modelo por cenário em MAE Alarme Simétrico) ===")
    best = summary_df.sort_values("alarm_mae_sym_min").groupby("scenario", as_index=False).first()
    cols_show = [
        "scenario",
        "model",
        "alarm_mae_sym_min",
        "alarm_bias_min",
        "penalized_err_min",
        "mae_h5",
        "cov_all",
        "width_h15",
        "width_h2",
        "shrink_ratio_2_vs_15",
    ]
    print(best[cols_show].to_string(index=False))
    print(f"\nResultados completos salvos em {OUT_RESULTS}")


if __name__ == "__main__":
    main()
