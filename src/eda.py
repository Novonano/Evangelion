"""Análise exploratória (EDA) das 5 campanhas em Dados/ e geração de gráficos."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import ROOT, load_all_campaigns
from src.preprocessing import preprocess_prefix_causal


OUT_EDA = ROOT / "output" / "eda"


def run_eda() -> pd.DataFrame:
    OUT_EDA.mkdir(parents=True, exist_ok=True)
    campaigns = load_all_campaigns()

    rows = []
    processed_by_camp: dict[str, list[tuple]] = {}

    for cname, trials in campaigns.items():
        processed_by_camp[cname] = []
        for tr in trials:
            sub, info = preprocess_prefix_causal(tr.df, has_rgb=tr.has_rgb)
            idx_cut = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            rcut = sub.loc[idx_cut]
            t_rel_cut = float(tr.cut_min - info["t_plate"])
            processed_by_camp[cname].append((tr, sub, info, t_rel_cut))

            rows.append(
                {
                    "campaign": cname,
                    "trial_id": tr.trial_id,
                    "sensor": tr.metadata.get("sensor"),
                    "has_rgb": tr.has_rgb,
                    "cut_source": tr.cut_source,
                    "n_points": len(sub),
                    "cadence_min": tr.metadata.get("cadence_min"),
                    "t_plate_min": info["t_plate"],
                    "cut_log_min": tr.cut_min,
                    "cut_rel_min": t_rel_cut,
                    "temperature_c": tr.temperature_c,
                    "R0": info.get("R0"),
                    "G0": info.get("G0"),
                    "B0": info.get("B0"),
                    "R_norm_at_cut": float(rcut["R_norm"]) if tr.has_rgb else np.nan,
                    "G_norm_at_cut": float(rcut["G_norm"]) if tr.has_rgb else np.nan,
                    "B_norm_at_cut": float(rcut["B_norm"]),
                    "RG_ratio_at_cut": float(rcut["RG_ratio"]) if tr.has_rgb else np.nan,
                    "RB_ratio_at_cut": float(rcut["RB_ratio"]) if tr.has_rgb else np.nan,
                    "is_nov18_7": tr.metadata.get("is_nov18_7", True),
                }
            )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(OUT_EDA / "trials_inventory.csv", index=False)

    # 1. Gráfico: Curvas R_norm pós-inserção de Nov18 e Dec2 lado a lado com ponto de corte
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, cname in zip(axes, ["Nov18", "Dec2"]):
        for tr, sub, info, t_rel_cut in processed_by_camp[cname]:
            label = f"{tr.trial_id} ({t_rel_cut:.1f}m)"
            ax.plot(sub["t_rel"], sub["R_norm"], alpha=0.8, linewidth=1.4, label=label)
            idx_c = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            ax.scatter([sub.loc[idx_c, "t_rel"]], [sub.loc[idx_c, "R_norm"]], s=35, zorder=5, edgecolor="k")
        ax.axhline(1.92, color="crimson", linestyle="--", linewidth=1.2, label="Ref R/R0 = 1.92")
        ax.set_title(f"{cname}: Canal Red Normalizado (R / R0)", fontsize=12)
        ax.set_xlabel("Tempo desde inserção da placa (min)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower right")
    axes[0].set_ylabel("R / R0 (razão óptica causal)")
    fig.suptitle("Regime QY-31 Padronizado: Transferência do Sinal Red entre Nov18 e Dec2", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_EDA / "nov18_dec2_red_curves.png", dpi=150)
    plt.close(fig)

    # 2. Gráfico: Comparação dos 3 canais (R, G, B) em Oct30, Nov18 e Dec2
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex="col")
    for col_i, cname in enumerate(["Oct30", "Nov18", "Dec2"]):
        for row_i, (chan, title) in enumerate([("R_norm", "Red / R0"), ("G_norm", "Green / G0"), ("B_norm", "Blue / B0")]):
            ax = axes[row_i, col_i]
            for tr, sub, info, t_rel_cut in processed_by_camp[cname]:
                ax.plot(sub["t_rel"], sub[chan], alpha=0.75, linewidth=1.2)
                idx_c = int((sub["time_min"] - tr.cut_min).abs().idxmin())
                ax.scatter([sub.loc[idx_c, "t_rel"]], [sub.loc[idx_c, chan]], s=24, color="black", zorder=5)
            if row_i == 0:
                ax.set_title(f"{cname}", fontsize=12, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel(title, fontsize=10)
            if row_i == 2:
                ax.set_xlabel("t_rel (min)")
            ax.grid(True, alpha=0.25)
    fig.suptitle("Evolução Óptica Multi-Canal (R, G, B) e Pontos de Corte (pontos pretos)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_EDA / "qy31_multichannel_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Gráfico: Campanhas Blue-only (Sep9 e Sep23)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, cname in zip(axes, ["Sep9", "Sep23"]):
        for tr, sub, info, t_rel_cut in processed_by_camp[cname]:
            ax.plot(sub["t_rel"], sub["B_norm"], alpha=0.75, linewidth=1.3, label=f"{tr.trial_id} ({t_rel_cut:.1f}m)")
            idx_c = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            ax.scatter([sub.loc[idx_c, "t_rel"]], [sub.loc[idx_c, "B_norm"]], s=30, color="black", zorder=5)
        ax.set_title(f"{cname}: Canal Blue Normalizado (B / B0)", fontsize=12)
        ax.set_xlabel("Tempo (min)")
        ax.set_ylabel("B / B0")
        ax.grid(True, alpha=0.3)
        if cname == "Sep23":
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_EDA / "sep9_sep23_blue_curves.png", dpi=150)
    plt.close(fig)

    return summary_df


if __name__ == "__main__":
    df = run_eda()
    print(f"EDA concluída: {len(df)} ensaios salvos em {OUT_EDA / 'trials_inventory.csv'}")
    print(df.groupby("campaign")[["cut_rel_min", "R_norm_at_cut", "G_norm_at_cut", "B_norm_at_cut"]].agg(["count", "mean", "std"]))
