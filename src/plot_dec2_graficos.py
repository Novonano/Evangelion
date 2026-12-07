"""Gera gráficos de tempo real (definido) vs tempo previsto para Dec2 na pasta gráficos/."""

from __future__ import annotations

from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import ROOT


OUT_DIR = ROOT / "gráficos"
DEC2_CSV = ROOT / "output" / "dec2_study" / "dec2_benchmark_per_trial.csv"
DEC2_STUDY_DIR = ROOT / "output" / "dec2_study"

TOP_MODELS = [
    "Limiar_Red_Puro",
    "Limiar_Optico_Red",
    "Sigmoide_Causal_Online",
    "Hibrido_Limiar_ML_RGB",
    "ML_v2_huber",
    "ML_v2_ridge",
    "KNN_Trajetoria_Causal",
    "Ensemble_Causal_Dec2",
    "Ensemble_Causal_Dec2_Margem0.8m",
]

PROTO_LABELS = {
    "LOO_Dec2": "LOO Dec2 (Deixa-um-fora em Dec2)",
    "LODO_Dec2": "LODO Dec2 (Entre dias: 27/11 ↔ 01/12)",
    "Incremental_Nov18_plus_Dec2": "Incremental (Treino Nov18 + 7 Dec2)",
    "Transfer_Nov18_to_Dec2": "Transferência Pura (Treino só Nov18 → Dec2)",
}


def prepare_df() -> pd.DataFrame:
    df = pd.read_csv(DEC2_CSV)
    df["ensaio"] = df["trial"].str.replace("Dec2/", "", regex=False)
    # Tempo previsto efetivo (tempo do alarme quando disparou; senão cut + sym_err)
    df["pred_min"] = df["cut_min"] + df["sym_err_min"]
    return df


def plot_scatter_real_vs_pred(df: pd.DataFrame, proto: str) -> None:
    """Grid 3x3 de gráficos Real vs Previsto para os 9 algoritmos principais."""
    sub = df[(df["protocol"] == proto) & (df["model"].isin(TOP_MODELS))]
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 13))

    for ax, mod in zip(axes.flat, TOP_MODELS):
        g = sub[sub["model"] == mod].sort_values("ensaio")
        real = g["cut_min"].to_numpy()
        pred = g["pred_min"].to_numpy()
        mae = float(np.mean(np.abs(pred - real)))
        bias = float(np.mean(pred - real))

        lo = min(real.min(), pred.min()) - 1.5
        hi = max(real.max(), pred.max()) + 1.5
        grid = np.linspace(lo, hi, 50)
        ax.fill_between(grid, grid - 2.0, grid + 2.0, color="#93c5fd", alpha=0.22, label="±2 min")
        ax.fill_between(grid, grid - 1.0, grid + 1.0, color="#3b82f6", alpha=0.25, label="±1 min")
        ax.plot(grid, grid, color="#dc2626", linestyle="--", linewidth=1.3, label="Previsto = Real")

        ax.scatter(real, pred, s=55, color="#1d4ed8", edgecolor="white", linewidth=0.8, zorder=5)
        for _, row in g.iterrows():
            ax.annotate(
                row["ensaio"],
                (row["cut_min"], row["pred_min"]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7.5,
                color="#111827",
            )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{mod}\nMAE = {mae:.2f} min | Viés = {bias:+.2f} min", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Tempo de Corte Definido (min)", fontsize=8.5)
        ax.set_ylabel("Tempo Previsto (min)", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        if mod == TOP_MODELS[0]:
            ax.legend(fontsize=7.5, loc="upper left")

    fig.suptitle(f"Tempo Definido vs Tempo Previsto (Dec2) — {PROTO_LABELS[proto]}", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"real_vs_previsto_{proto}.png", dpi=150)
    plt.close(fig)


def plot_bars_by_trial(df: pd.DataFrame, proto: str, models_show: list[str]) -> None:
    """Barras agrupadas: Tempo Definido vs Tempo Previsto em cada ensaio log16..log23."""
    sub = df[(df["protocol"] == proto) & (df["model"].isin(models_show))]
    ensaios = sorted(sub["ensaio"].unique())
    x = np.arange(len(ensaios))
    n_series = 1 + len(models_show)
    width = 0.82 / n_series

    fig, ax = plt.subplots(figsize=(14, 6))
    # Corte real
    real_vals = [float(sub[sub["ensaio"] == e]["cut_min"].iloc[0]) for e in ensaios]
    ax.bar(x - 0.41 + width * 0.5, real_vals, width=width, color="#111827", label="Corte Definido (Real)")

    palette = ["#2563eb", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444"]
    for i, mod in enumerate(models_show):
        g = sub[sub["model"] == mod].set_index("ensaio")
        vals = [float(g.loc[e, "pred_min"]) for e in ensaios]
        mae = float(np.mean(np.abs(np.array(vals) - np.array(real_vals))))
        offset = -0.41 + width * (i + 1.5)
        ax.bar(x + offset, vals, width=width, color=palette[i % len(palette)], alpha=0.88, label=f"{mod} (MAE {mae:.2f}m)")

    ax.set_xticks(x)
    ax.set_xticklabels(ensaios, fontsize=10, fontweight="bold")
    ax.set_ylabel("Tempo no log (min)", fontsize=10.5)
    ax.set_xlabel("Ensaio Dec2", fontsize=10.5)
    ax.set_ylim(max(0, min(real_vals) - 7), max(real_vals) + 6)
    ax.set_title(f"Comparação Ensaio a Ensaio (Real vs Previsto) — {PROTO_LABELS[proto]}", fontsize=12.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"barras_real_vs_previsto_{proto}.png", dpi=150)
    plt.close(fig)


def plot_error_heatmap(df: pd.DataFrame, proto: str) -> None:
    """Mapa de calor do erro (Previsto - Real) para TODOS os 15 algoritmos x 8 ensaios."""
    sub = df[df["protocol"] == proto]
    piv = sub.pivot(index="model", columns="ensaio", values="sym_err_min")
    # Ordenar modelos por MAE crescente
    mae_order = piv.abs().mean(axis=1).sort_values().index
    piv = piv.loc[mae_order]
    maes = piv.abs().mean(axis=1)

    fig, ax = plt.subplots(figsize=(11.5, 8))
    data = piv.to_numpy(dtype=float)
    vmax = max(3.5, float(np.nanpercentile(np.abs(data), 92)))
    im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels(piv.columns, fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels([f"{m}  (MAE {maes[m]:.2f}m)" for m in piv.index], fontsize=8.8)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt_color = "white" if abs(val) > 0.55 * vmax else "#111827"
            ax.text(j, i, f"{val:+.2f}", ha="center", va="center", color=txt_color, fontsize=8.2, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Erro = Previsto − Definido (min)  |  + atraso / − adiantamento", fontsize=9)
    ax.set_title(f"Mapa de Erros de Todos os 15 Algoritmos (Dec2) — {PROTO_LABELS[proto]}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"mapa_erros_15_algoritmos_{proto}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = prepare_df()

    bar_sets = {
        "LOO_Dec2": ["Limiar_Red_Puro", "ML_v2_huber", "KNN_Trajetoria_Causal", "Ensemble_Causal_Dec2_Margem0.8m"],
        "LODO_Dec2": ["Limiar_Red_Puro", "ML_v2_huber", "KNN_Trajetoria_Causal", "Hibrido_Limiar_ML_RGB"],
        "Incremental_Nov18_plus_Dec2": ["Limiar_Optico_Red", "ML_v2_huber", "Ensemble_Causal_Dec2_Margem0.8m", "Sigmoide_Causal_Online"],
        "Transfer_Nov18_to_Dec2": ["Limiar_Red_Puro", "Hibrido_Limiar_ML_RGB", "Sigmoide_Causal_Online", "Ensemble_Causal_Dec2"],
    }

    for proto in ["LOO_Dec2", "LODO_Dec2", "Incremental_Nov18_plus_Dec2", "Transfer_Nov18_to_Dec2"]:
        plot_scatter_real_vs_pred(df, proto)
        plot_bars_by_trial(df, proto, bar_sets[proto])
        plot_error_heatmap(df, proto)

    # Copiar também os gráficos de trajetórias temporais (previsão contínua + intervalo provável)
    for png in sorted(DEC2_STUDY_DIR.glob("best_trajectories_*.png")):
        dest_name = png.name.replace("best_trajectories_", "trajetoria_intervalo_")
        shutil.copy2(png, OUT_DIR / dest_name)

    files = sorted(p.name for p in OUT_DIR.glob("*.png"))
    print(f"Gerados {len(files)} gráficos em {OUT_DIR}:")
    for f in files:
        print("  -", f)


if __name__ == "__main__":
    main()
