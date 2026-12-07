"""Plota as séries temporais de Dec2 (log16..log23) com o ponto anotado e a previsão causal."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import ROOT, load_dec2, load_nov18
from src.high_roi_experiments import UnifiedCoagulationPredictor, simulate_unified_trial
from src.preprocessing_lab import PrepConfig, preprocess_with_config


OUT_GRAFICOS = ROOT / "gráficos"


def main() -> None:
    OUT_GRAFICOS.mkdir(parents=True, exist_ok=True)
    dec2 = load_dec2()
    nov18 = load_nov18()

    # Pré-processamento vencedor para visualização da curva limpa R/R0 e modelo campeão Unificado_Precisao_Log
    prep_vis = PrepConfig("Base0.5_1.5_SMA0.8", "hampel", "0.5_1.5", "ratio", "sma_0.8")
    prep_log = PrepConfig("Base0.5_1.5_Log_SMA0.8", "hampel", "0.5_1.5", "log_ratio", "sma_0.8")

    # Rodar validação estritamente causal (Incremental Nov18 + 7 Dec2 -> 1 Dec2) e também LOO puro em Dec2
    results_inc = []
    results_loo = []

    for i, test_tr in enumerate(dec2):
        others_dec2 = [t for j, t in enumerate(dec2) if j != i]

        m_inc = UnifiedCoagulationPredictor(
            prep_cfg=prep_log,
            feat_set="compact_r_b_10",
            alpha=40.0,
            epsilon=1.35,
            w_knn=0.0,
            margin=0.70,
            label="Unificado_Precisao_Log",
        )
        m_inc.fit(nov18 + others_dec2, calibrate_intervals=True)
        res_inc = simulate_unified_trial(m_inc, test_tr)

        m_loo = UnifiedCoagulationPredictor(
            prep_cfg=prep_log,
            feat_set="compact_r_b_10",
            alpha=40.0,
            epsilon=1.35,
            w_knn=0.0,
            margin=0.70,
            label="Unificado_Precisao_Log_LOO",
        )
        m_loo.fit(others_dec2, calibrate_intervals=True)
        res_loo = simulate_unified_trial(m_loo, test_tr)

        sub_vis, info_vis = preprocess_with_config(test_tr.df, prep_vis)
        results_inc.append((test_tr, sub_vis, info_vis, res_inc))
        results_loo.append((test_tr, sub_vis, info_vis, res_loo))

    # --- GRÁFICO 1: Grid 2x4 com cada série temporal de Dec2 + Ponto Anotado + Previsão + Intervalo ---
    mae_inc = float(np.mean([r[3]["sym_abs_err_min"] for r in results_inc]))
    mae_loo = float(np.mean([r[3]["sym_abs_err_min"] for r in results_loo]))

    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.2), sharey=True)
    for idx, ((tr, sub, info, r_inc), (_, _, _, r_loo)) in enumerate(zip(results_inc, results_loo)):
        ax = axes[idx // 4][idx % 4]
        t_plate = float(info["t_plate"])
        t_rel = sub["t_rel"].to_numpy(dtype=float)
        r_norm = sub["R_norm"].to_numpy(dtype=float)
        b_norm = sub["B_norm"].to_numpy(dtype=float)

        cut_rel = float(tr.cut_min - t_plate)
        pred_inc_rel = float((r_inc["cut_min"] + r_inc["sym_err_min"]) - t_plate)
        pred_loo_rel = float((r_loo["cut_min"] + r_loo["sym_err_min"]) - t_plate)
        pre_rel = float(r_loo["pre_alert_min"] - t_plate) if r_loo["pre_alert_min"] is not None else None

        # Intervalo provável dinâmico (LOO) medido 2 min antes do corte
        fcs_pre = [f for f in r_loo["forecasts"] if f.t_now <= r_loo["cut_min"] + 1e-6]
        if fcs_pre:
            fc_near = min(fcs_pre, key=lambda f: abs(f.t_now - (r_loo["cut_min"] - 2.0)))
            lo_rel = fc_near.low_min - t_plate
            hi_rel = fc_near.high_min - t_plate
            ax.axvspan(lo_rel, hi_rel, color="#3b82f6", alpha=0.14, label="Intervalo provável (a -2m)")

        # Séries temporais (Red normalizado principal + Blue normalizado discreto)
        ax.plot(t_rel, r_norm, color="#b91c1c", linewidth=2.0, label="Sinal Red (R/R0)")
        ax.plot(t_rel, b_norm, color="#64748b", linewidth=1.1, alpha=0.6, linestyle=":", label="Sinal Blue (B/B0)")

        # Valores sobre a curva R/R0
        y_cut = float(np.interp(cut_rel, t_rel, r_norm))
        y_pred_inc = float(np.interp(pred_inc_rel, t_rel, r_norm))
        y_pred_loo = float(np.interp(pred_loo_rel, t_rel, r_norm))

        # Pré-alerta
        if pre_rel is not None:
            ax.axvline(pre_rel, color="#f59e0b", linestyle=":", linewidth=1.4, label=f"Pré-alerta ({pre_rel:.1f}m)")

        # Ponto Anotado (Corte Real)
        ax.axvline(cut_rel, color="#111827", linestyle="--", linewidth=1.6, label=f"Corte Anotado ({cut_rel:.1f}m)")
        ax.scatter([cut_rel], [y_cut], s=110, color="#111827", marker="*", zorder=7)

        # Previsão Incremental (Nov18+Dec2) e LOO (Dec2)
        ax.axvline(pred_inc_rel, color="#16a34a", linestyle="-.", linewidth=1.6, label=f"Previsto Inc ({pred_inc_rel:.1f}m)")
        ax.scatter([pred_inc_rel], [y_pred_inc], s=70, color="#16a34a", marker="D", edgecolor="white", linewidth=0.8, zorder=8)

        ax.scatter([pred_loo_rel], [y_pred_loo], s=55, color="#2563eb", marker="o", edgecolor="white", linewidth=0.8, zorder=7,
                   label=f"Previsto LOO ({pred_loo_rel:.1f}m)")

        err_s = r_inc["sym_err_min"] * 60.0
        ax.set_title(
            f"{tr.trial_id} ({tr.metadata['date'][5:]}) | Anot={cut_rel:.0f}m | Prev={pred_inc_rel:.1f}m ({err_s:+.0f}s)",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_xlabel("Tempo após inserção da placa (min)", fontsize=8.5)
        if idx % 4 == 0:
            ax.set_ylabel("Razão Óptica Normalizada (S / S0)", fontsize=9)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7.0, loc="upper left", framealpha=0.9)

    fig.suptitle(
        f"Dec2: Séries Temporais (R/R0 e B/B0), Corte Anotado e Previsão Causal (Unificado_Precisao_Log)\n"
        f"MAE Incremental (Nov18+Dec2) = {mae_inc:.2f} min ({mae_inc*60:.0f} s) | MAE LOO (só Dec2) = {mae_loo:.2f} min ({mae_loo*60:.0f} s)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out1 = OUT_GRAFICOS / "dec2_series_temporais_previsao_vs_anotado.png"
    fig.savefig(out1, dpi=150)
    plt.close(fig)

    # --- GRÁFICO 2: Todas as 8 séries sobrepostas com Ponto Anotado (*) e Previsto (◆) ---
    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    cmap = plt.cm.tab10(np.linspace(0, 0.85, len(results_inc)))

    for i, (tr, sub, info, r_inc) in enumerate(results_inc):
        t_plate = float(info["t_plate"])
        t_rel = sub["t_rel"].to_numpy(dtype=float)
        r_norm = sub["R_norm"].to_numpy(dtype=float)
        cut_rel = float(tr.cut_min - t_plate)
        pred_rel = float((r_inc["cut_min"] + r_inc["sym_err_min"]) - t_plate)

        y_cut = float(np.interp(cut_rel, t_rel, r_norm))
        y_pred = float(np.interp(pred_rel, t_rel, r_norm))

        ax.plot(t_rel, r_norm, color=cmap[i], linewidth=1.7, alpha=0.85,
                label=f"{tr.trial_id}: Anot={cut_rel:.0f}m | Prev={pred_rel:.1f}m ({r_inc['sym_err_min']:+.2f}m)")
        ax.scatter([cut_rel], [y_cut], s=130, color=cmap[i], marker="*", edgecolor="black", linewidth=0.7, zorder=6)
        ax.scatter([pred_rel], [y_pred], s=65, color=cmap[i], marker="D", edgecolor="white", linewidth=0.9, zorder=7)
        # Linha ligando ponto anotado ao previsto
        ax.plot([cut_rel, pred_rel], [y_cut, y_pred], color="black", linewidth=1.1, alpha=0.7, zorder=5)

    # Legenda auxiliar de marcadores
    ax.scatter([], [], s=130, color="gray", marker="*", edgecolor="black", label="★ = Corte Anotado (Real)")
    ax.scatter([], [], s=65, color="gray", marker="D", edgecolor="white", label="◆ = Corte Previsto (Causal)")

    ax.set_title(
        f"Dec2: Todas as 8 Séries Temporais (R/R0) — Corte Anotado (★) vs Previsão Causal (◆) | MAE = {mae_inc:.2f} min ({mae_inc*60:.0f} s)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlabel("Tempo após inserção da placa (min)", fontsize=10.5)
    ax.set_ylabel("Canal Red Normalizado (R / R0, Base [0,5–1,5] min)", fontsize=10.5)
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.3, loc="lower right", ncol=2, framealpha=0.92)
    fig.tight_layout()
    out2 = OUT_GRAFICOS / "dec2_series_temporais_sobrepostas_resumo.png"
    fig.savefig(out2, dpi=150)
    plt.close(fig)

    print(f"Gráficos salvos com sucesso:\n  - {out1}\n  - {out2}")


if __name__ == "__main__":
    main()
