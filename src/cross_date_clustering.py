"""Agrupamento (clustering) cross-date de todas as 46 séries temporais das 5 datas
e teste causal: Modelo por Cluster/Vizinhos Cross-Date vs Modelo por Data vs Global.

Extrai o canal óptico primário de cada ensaio:
  - Sep9 e Sep23 (Log1, Log2): Blue
  - Sep23 (Log12..16), Oct30, Nov18, Dec2: Red

Compara as séries usando normalização invariante à escala do sensor (forma pura Z-score + DTW)
e avalia estritamente causalmente se agrupar séries parecidas de datas diferentes melhora a
previsão do ponto de corte frente a um modelo separado por data.
"""

from __future__ import annotations

from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.linear_model import HuberRegressor
from sklearn.manifold import MDS
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.algorithms import _causal_slope, _causal_smooth
from src.data_loader import ROOT, Trial, load_all_campaigns
from src.preprocessing import preprocess_prefix_causal
from src.preprocessing_lab import PrepConfig, preprocess_with_config


OUT_CLUST = ROOT / "output" / "cross_date_clustering"
OUT_GRAFICOS = ROOT / "gráficos"

PREP_QY31 = PrepConfig("Base0.5_1.5_SMA0.8", "hampel", "0.5_1.5", "ratio", "sma_0.8")
CAMPAIGN_COLORS = {
    "Sep9": "#ef4444",
    "Sep23": "#f59e0b",
    "Oct30": "#10b981",
    "Nov18": "#3b82f6",
    "Dec2": "#8b5cf6",
}


def get_primary_series_causal(tr: Trial) -> tuple[np.ndarray, np.ndarray, float, float, str]:
    """Retorna (t_rel, P_norm_smooth, t_plate, cut_rel, primary_channel) estritamente causal."""
    if tr.campaign in {"Nov18", "Dec2"}:
        sub, info = preprocess_with_config(tr.df, PREP_QY31)
        t_rel = sub["t_rel"].to_numpy(dtype=float)
        p_sm = sub["R_norm"].to_numpy(dtype=float)
        ch = "Red"
    else:
        sub, info = preprocess_prefix_causal(tr.df, has_rgb=tr.has_rgb)
        t_rel = sub["t_rel"].to_numpy(dtype=float)
        if tr.has_rgb and "R_norm" in sub.columns:
            p_raw = sub["R_norm"].to_numpy(dtype=float)
            ch = "Red"
        else:
            p_raw = sub["B_norm"].to_numpy(dtype=float)
            ch = "Blue"
        p_sm = _causal_smooth(p_raw, t_rel, win_min=0.8)

    t_plate = float(info["t_plate"])
    cut_rel = float(tr.cut_min - t_plate)
    return t_rel, p_sm, t_plate, cut_rel, ch


def dtw_distance(a: np.ndarray, b: np.ndarray, band: int = 4) -> float:
    """Distância DTW com janela de Sakoe-Chiba para comparar formas temporais."""
    n, m = len(a), len(b)
    dp = np.full((n + 1, m + 1), np.inf, dtype=float)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - band)
        j_hi = min(m, i + band)
        for j in range(j_lo, j_hi + 1):
            cost = (a[i - 1] - b[j - 1]) ** 2
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(np.sqrt(dp[n, m] / max(n, m)))


def zscore_shape(y: np.ndarray) -> np.ndarray:
    """Normaliza forma da curva para média 0 e desvio 1 (invariante ao ganho do sensor)."""
    std = float(np.std(y))
    if std < 1e-6:
        return np.zeros_like(y)
    return (y - float(np.mean(y))) / std


def minmax_shape(y: np.ndarray) -> np.ndarray:
    """Normaliza curva para [0, 1] (usado apenas na EDA da forma completa até o corte)."""
    lo, hi = float(np.min(y)), float(np.max(y))
    if hi - lo < 1e-6:
        return np.zeros_like(y)
    return (y - lo) / (hi - lo)


def extract_scale_invariant_causal_features(t_rel: np.ndarray, p_sm: np.ndarray, t_now: float) -> np.ndarray:
    """Extrai features causais INVARIANTES À ESCALA DO SENSOR a partir do prefixo [0, t_now].

    Permite comparar e treinar modelos misturando Sep9 (+11%), Oct30 (+12%) e Nov18/Dec2 (+95%)
    sem que o ganho absoluto do hardware domine o modelo.
    """
    m = t_rel <= t_now + 1e-9
    t = t_rel[m]
    p = p_sm[m]
    if len(t) < 4:
        return np.zeros(18, dtype=float)

    # Perfil de forma causal em 8 âncoras relativas ao tempo decorrido [0%, 14%, ..., 100% de t_now]
    rel_grid = np.linspace(max(0.5, t[0]), t[-1], 8)
    y_grid = np.interp(rel_grid, t, p)
    # Normalização causal pela amplitude observada até agora (delta_max_so_far)
    delta = p - 1.0
    max_so_far = max(float(np.max(delta)), 0.02)
    cur_delta = float(delta[-1])
    cur_frac_of_max = float(cur_delta / max_so_far)

    z_grid = zscore_shape(y_grid)

    # Inclinações normalizadas pela amplitude observada até agora (invariante ao ganho!)
    s1 = _causal_slope(t, p, 1.5) / max_so_far
    s3 = _causal_slope(t, p, 3.0) / max_so_far
    s6 = _causal_slope(t, p, 6.0) / max_so_far
    accel = s1 - s6

    # Derivada máxima observada até agora e razão de desaceleração (dr_now / dr_peak)
    gt = np.arange(max(1.0, t[0]), t[-1] + 1e-6, 0.5)
    if len(gt) >= 5:
        gp = np.interp(gt, t, p)
        dy = (gp[2:] - gp[:-2]) / (gt[2:] - gt[:-2])
        i_pk = int(np.argmax(dy))
        dr_pk = float(dy[i_pk])
        t_pk = float(gt[i_pk + 1])
        since_pk = max(0.0, t[-1] - t_pk)
        dr_ratio = float(np.clip(_causal_slope(t, p, 2.5) / max(dr_pk, 1e-4), -1.0, 2.0))
    else:
        t_pk, since_pk, dr_ratio = float(t[-1]), 0.0, 1.0

    # Fração do tempo já passada acima de 20% e 50% da subida observada até agora
    idx_20 = np.where(delta >= 0.20 * max_so_far)[0]
    t_20 = float(t[idx_20[0]]) if len(idx_20) else float(t[-1])
    idx_50 = np.where(delta >= 0.50 * max_so_far)[0]
    t_50 = float(t[idx_50[0]]) if len(idx_50) else float(t[-1])

    # Área normalizada (fração de preenchimento sob a curva até t_now -> mede quão sigmoidal/tardia é a subida)
    area = float(np.trapezoid(np.maximum(0.0, delta), t)) / max(max_so_far * max(t[-1], 1.0), 1e-4)

    return np.asarray(
        [
            float(t[-1]),
            cur_frac_of_max,
            s1,
            s3,
            s6,
            accel,
            t_pk,
            since_pk,
            dr_ratio,
            t_20,
            t_50,
            area,
            float(z_grid[1]),
            float(z_grid[3]),
            float(z_grid[5]),
            float(z_grid[6]),
            float(z_grid[7]),
            float(np.log1p(max(0.0, cur_delta))),
        ],
        dtype=float,
    )


def causal_prefix_signature(t_rel: np.ndarray, p_sm: np.ndarray, t_horizon: float = 12.0) -> np.ndarray:
    """Assinatura causal de forma do prefixo [1.0, t_horizon] min (invariante à escala)."""
    grid = np.linspace(1.0, t_horizon, 24)
    y = np.interp(grid, t_rel, p_sm)
    return zscore_shape(y)


def full_kinetic_signature(t_rel: np.ndarray, p_sm: np.ndarray, cut_rel: float) -> np.ndarray:
    """Assinatura da forma cinética completa em tempo normalizado u in [0, 1] até o corte (para EDA)."""
    grid = np.linspace(0.5, cut_rel, 30)
    y = np.interp(grid, t_rel, p_sm)
    return minmax_shape(y)


def run_exploratory_clustering(records: list[dict]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Agrupa todas as 46 séries por forma cinética (prefixo causal 12m E forma completa)."""
    n = len(records)

    # 1. Matriz de distâncias DTW no prefixo causal [1, 12 min] (100% causal — antes de qualquer corte!)
    sigs_12 = [r["sig_12m"] for r in records]
    dist_12 = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = dtw_distance(sigs_12[i], sigs_12[j], band=3)
            dist_12[i, j] = dist_12[j, i] = d

    # 2. Matriz de distâncias DTW na forma cinética completa [0, cut] (EDA pura da física)
    sigs_full = [r["sig_full"] for r in records]
    dist_full = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = dtw_distance(sigs_full[i], sigs_full[j], band=4)
            dist_full[i, j] = dist_full[j, i] = d

    # Clustering hierárquico (average linkage sobre matriz DTW -> válido para qualquer métrica!)
    Z_12 = linkage(squareform(dist_12), method="average")
    Z_full = linkage(squareform(dist_full), method="average")

    # Testar K=4 clusters (número natural de regimes cinéticos)
    labels_12 = fcluster(Z_12, t=4, criterion="maxclust")
    labels_full = fcluster(Z_full, t=4, criterion="maxclust")

    # Encontrar o vizinho mais próximo de OUTRA data para cada ensaio (tanto em 12m causal quanto completo)
    rows = []
    for i, r in enumerate(records):
        # Mais próximo geral (excluindo si mesmo)
        d_all = dist_12[i].copy()
        d_all[i] = np.inf
        j_near = int(np.argmin(d_all))

        # Mais próximo de OUTRA data
        d_other = dist_12[i].copy()
        for j, rj in enumerate(records):
            if rj["campaign"] == r["campaign"]:
                d_other[j] = np.inf
        j_other = int(np.argmin(d_other))

        # Mais próximo na forma completa de OUTRA data
        df_other = dist_full[i].copy()
        for j, rj in enumerate(records):
            if rj["campaign"] == r["campaign"]:
                df_other[j] = np.inf
        jf_other = int(np.argmin(df_other))

        rows.append(
            {
                "full_id": r["full_id"],
                "campaign": r["campaign"],
                "channel": r["channel"],
                "cut_rel": round(r["cut_rel"], 2),
                "cluster_causal_12m": int(labels_12[i]),
                "cluster_forma_completa": int(labels_full[i]),
                "vizinho_12m_geral": records[j_near]["full_id"],
                "dist_12m_geral": round(float(d_all[j_near]), 3),
                "vizinho_12m_outra_data": records[j_other]["full_id"],
                "dist_12m_outra_data": round(float(d_other[j_other]), 3),
                "cut_vizinho_12m_outra_data": round(records[j_other]["cut_rel"], 2),
                "vizinho_completo_outra_data": records[jf_other]["full_id"],
                "dist_completo_outra_data": round(float(df_other[jf_other]), 3),
                "cut_vizinho_completo_outra": round(records[jf_other]["cut_rel"], 2),
            }
        )

    clust_df = pd.DataFrame(rows)
    clust_df.to_csv(OUT_CLUST / "clusters_46_series.csv", index=False)
    return clust_df, dist_12, dist_full, Z_12


def run_causal_modeling_comparison(records: list[dict], dist_12: np.ndarray) -> pd.DataFrame:
    """Compara LOO estritamente causal nos 46 ensaios:
      1. Modelo_Por_Data (treina só na própria campanha)
      2. Modelo_Global_46 (treina nos outros 45 ensaios das 5 datas)
      3. Modelo_Cluster_Causal_K4 (treina apenas no cluster causal cross-date do ensaio)
      4. Modelo_Vizinhos_CrossDate_K10 (treina nos 10 ensaios mais parecidos em forma de qualquer data)
      5. Modelo_Vizinhos_CrossDate_K15 (15 mais parecidos de qualquer data)
      6. Modelo_Hibrido_Data_mais_Vizinhos (própria data + top 6 mais parecidos de outras datas!)
      7. Modelo_So_Outras_Datas_Top10 (usa APENAS os 10 mais parecidos de OUTRAS datas — zero mesma data!)
    """
    n = len(records)

    # Pré-extrair features invariantes à escala em grade de 1.0 min de 4 min até cut_rel (para treino)
    # e em t = 12 min, cut - 5 min, cut - 2 min e streaming a cada 0.5 min (para teste causal!)
    for r in records:
        t_rel, p_sm, cut_rel = r["t_rel"], r["p_sm"], r["cut_rel"]
        t_tr_grid = np.arange(4.0, cut_rel + 1e-6, 1.0)
        X_tr, y_tr, rem_tr = [], [], []
        for tq in t_tr_grid:
            if (t_rel <= tq).sum() < 4:
                continue
            X_tr.append(extract_scale_invariant_causal_features(t_rel, p_sm, float(tq)))
            y_tr.append(cut_rel)
            rem_tr.append(max(0.0, cut_rel - float(tq)))
        r["X_tr"] = np.asarray(X_tr, dtype=float)
        r["y_tr"] = np.asarray(y_tr, dtype=float)
        r["rem_tr"] = np.asarray(rem_tr, dtype=float)

        # Pontos de avaliação causal (12 min, -5 min, -2 min e streaming 0.5 min até cut+4m)
        t_end = min(float(t_rel[-1]), cut_rel + 4.0)
        t_eval = np.arange(4.0, t_end + 1e-6, 0.5)
        X_ev = [extract_scale_invariant_causal_features(t_rel, p_sm, float(tq)) for tq in t_eval]
        r["t_eval"] = t_eval
        r["X_ev"] = np.asarray(X_ev, dtype=float)

    def fit_and_eval_one(train_indices: list[int], train_weights: list[float], test_i: int) -> dict:
        X_list, y_list, w_list = [], [], []
        for idx, bw in zip(train_indices, train_weights):
            rec = records[idx]
            X_list.append(rec["X_tr"])
            y_list.append(rec["y_tr"])
            w_list.append(bw * np.where(rec["rem_tr"] <= 10.0, 1.5, 1.0))

        X_mat = np.vstack(X_list)
        y_vec = np.concatenate(y_list)
        w_vec = np.concatenate(w_list)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = make_pipeline(StandardScaler(), HuberRegressor(alpha=25.0, epsilon=1.35, max_iter=1000))
            model.fit(X_mat, y_vec, huberregressor__sample_weight=w_vec)

        rec_t = records[test_i]
        t_ev = rec_t["t_eval"]
        preds = model.predict(rec_t["X_ev"])
        cut = rec_t["cut_rel"]

        # Disparo causal de alarme (margem 0.5 min)
        trig = (preds - 0.5) <= t_ev
        ia = np.where(trig)[0]
        pre_m = t_ev <= cut + 1e-6
        if len(ia):
            err = float(t_ev[ia[0]] - cut)
        else:
            err = float(preds[pre_m][-1] - cut) if pre_m.any() else 20.0

        t_pre, p_pre = t_ev[pre_m], preds[pre_m]
        i12 = int(np.argmin(np.abs(t_pre - 12.0)))
        i5 = int(np.argmin(np.abs(t_pre - (cut - 5.0))))
        i2 = int(np.argmin(np.abs(t_pre - (cut - 2.0))))
        return {
            "err_alarm": err,
            "abs_err_alarm": abs(err),
            "mae_t12": abs(float(p_pre[i12] - cut)),
            "mae_h5": abs(float(p_pre[i5] - cut)),
            "mae_h2": abs(float(p_pre[i2] - cut)),
        }

    # Para cada ensaio i (LOO estritamente causal: clusters são ajustados apenas nos outros 45!)
    rows = []
    for i in range(n):
        other_idx = [j for j in range(n) if j != i]
        camp_i = records[i]["campaign"]

        # 1. Somente mesma data
        same_date = [j for j in other_idx if records[j]["campaign"] == camp_i]
        # 2. Global 45
        global_all = other_idx
        # 3. Cluster causal K=4 ajustado APENAS nos outros 45 -> atribui teste i ao centroide mais próximo em dist_12!
        sub_dist = dist_12[np.ix_(other_idx, other_idx)]
        Z_sub = linkage(squareform(sub_dist), method="average")
        cl_sub = fcluster(Z_sub, t=4, criterion="maxclust")
        # Atribui teste i ao cluster com menor distância média DTW aos seus membros (100% causal aos 12 min!)
        best_cl, best_d = None, np.inf
        for c_id in np.unique(cl_sub):
            members = [other_idx[k] for k, cid in enumerate(cl_sub) if cid == c_id]
            if len(members) < 3:
                continue
            d_mean = float(np.mean([dist_12[i, m] for m in members]))
            if d_mean < best_d:
                best_d, best_cl = d_mean, members
        cl_members = best_cl if best_cl is not None else other_idx

        # 4 & 5. Top-K vizinhos mais parecidos em forma causal (qualquer data), ponderados por 1/(d+0.2)
        d_to_others = [(dist_12[i, j], j) for j in other_idx]
        d_to_others.sort()
        top10 = [j for _, j in d_to_others[:10]]
        w_top10 = [1.0 / (d + 0.2) for d, _ in d_to_others[:10]]
        top15 = [j for _, j in d_to_others[:15]]
        w_top15 = [1.0 / (d + 0.2) for d, _ in d_to_others[:15]]

        # 6. Híbrido: própria data (peso 1.0) + top 6 vizinhos mais parecidos de OUTRAS datas (peso 0.6)
        other_dates_sorted = [(dist_12[i, j], j) for j in other_idx if records[j]["campaign"] != camp_i]
        other_dates_sorted.sort()
        top6_other = [j for _, j in other_dates_sorted[:6]]
        hyb_idx = same_date + top6_other
        hyb_w = [1.0] * len(same_date) + [0.6] * len(top6_other)

        # 7. Somente OUTRAS datas (top 10 mais parecidos de datas diferentes — testa transferência pura!)
        top10_other = [j for _, j in other_dates_sorted[:10]]
        w_top10_other = [1.0 / (d + 0.2) for d, _ in other_dates_sorted[:10]]

        strategies = [
            ("1_Modelo_Por_Data", same_date, [1.0] * len(same_date)),
            ("2_Modelo_Global_46", global_all, [1.0] * len(global_all)),
            ("3_Modelo_Cluster_CrossDate", cl_members, [1.0] * len(cl_members)),
            ("4_Vizinhos_CrossDate_K10", top10, w_top10),
            ("5_Vizinhos_CrossDate_K15", top15, w_top15),
            ("6_Propria_Data_mais_6Vizinhos", hyb_idx, hyb_w),
            ("7_So_Outras_Datas_Top10", top10_other, w_top10_other),
        ]

        for sname, tr_ids, tr_ws in strategies:
            m = fit_and_eval_one(tr_ids, tr_ws, i)
            rows.append(
                {
                    "strategy": sname,
                    "campaign": camp_i,
                    "full_id": records[i]["full_id"],
                    "cut_rel": records[i]["cut_rel"],
                    "n_train": len(tr_ids),
                    **m,
                }
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_CLUST / "cross_date_modeling_per_trial.csv", index=False)
    return res_df


def generate_plots(records: list[dict], clust_df: pd.DataFrame, dist_12: np.ndarray, Z_12: np.ndarray, res_df: pd.DataFrame) -> None:
    # Gráfico 1: Dendrograma DTW + Projeção MDS 2D das 46 séries coloridas por data
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))

    # Painel A: Dendrograma
    labels = [f"{r['campaign']}/{r['trial_id']} ({r['cut_rel']:.0f}m)" for r in records]
    dend = dendrogram(Z_12, labels=labels, orientation="right", leaf_font_size=7.2, ax=axes[0], color_threshold=0.0)
    # Colorir os rótulos por campanha!
    for lbl in axes[0].get_ymajorticklabels():
        camp = lbl.get_text().split("/")[0]
        lbl.set_color(CAMPAIGN_COLORS.get(camp, "black"))
        lbl.set_fontweight("bold")
    axes[0].set_title("A. Dendrograma DTW (Forma Causal [1–12 min])\nCores = Campanha/Data", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Distância DTW (forma normalizada)")

    # Painel B: Projeção MDS 2D com contorno dos clusters
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42, normalized_stress="auto")
    coords = mds.fit_transform(dist_12)
    for camp, col in CAMPAIGN_COLORS.items():
        m = clust_df["campaign"] == camp
        axes[1].scatter(coords[m, 0], coords[m, 1], s=75, color=col, edgecolor="white", linewidth=0.8, label=f"{camp} (n={m.sum()})", zorder=5)
    for idx, row in clust_df.iterrows():
        axes[1].annotate(
            f"C{row['cluster_causal_12m']}:{row['full_id'].split('/')[1]}",
            (coords[idx, 0], coords[idx, 1]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=6.8,
            alpha=0.85,
        )
    axes[1].set_title("B. Mapa 2D (MDS) de Similaridade das 46 Séries\n(Prefixo Causal 1–12 min, Invariante à Escala)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Dimensão MDS 1")
    axes[1].set_ylabel("Dimensão MDS 2")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=9, loc="best")

    fig.suptitle("Agrupamento Cross-Date das 46 Séries de Coagulação (Sep9, Sep23, Oct30, Nov18, Dec2)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_GRAFICOS / "clustering_cross_date_46_series.png", dpi=150)
    plt.close(fig)

    # Gráfico 2: Curvas médias de forma normalizada de cada Cluster (com composição de datas!)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    t_grid = np.linspace(1.0, 12.0, 24)
    for c_id in range(1, 5):
        ax = axes[c_id - 1]
        sub = clust_df[clust_df["cluster_causal_12m"] == c_id]
        counts = sub["campaign"].value_counts().to_dict()
        curves = []
        for idx in sub.index:
            camp = records[idx]["campaign"]
            sig = records[idx]["sig_12m"]
            curves.append(sig)
            ax.plot(t_grid, sig, color=CAMPAIGN_COLORS[camp], alpha=0.55, linewidth=1.3)
        if curves:
            ax.plot(t_grid, np.mean(curves, axis=0), color="black", linewidth=2.4, linestyle="--", label="Média do cluster")
        comp_str = ", ".join(f"{k}:{v}" for k, v in counts.items())
        ax.set_title(f"Cluster {c_id} (n={len(sub)}, corte {sub['cut_rel'].mean():.1f}m)\n{comp_str}", fontsize=9, fontweight="bold")
        ax.set_xlabel("Tempo (min)")
        ax.grid(True, alpha=0.25)
        if c_id == 1:
            ax.set_ylabel("Forma Z-score [1–12 min]")
            ax.legend(fontsize=8)
    fig.suptitle("Perfis Cinéticos de Cada Cluster Cross-Date (Cores indicam a Data de Origem)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_GRAFICOS / "clustering_perfis_por_grupo.png", dpi=150)
    plt.close(fig)

    # Gráfico 3: Comparação de MAE — Modelo Por Data vs Cluster Cross-Date vs Vizinhos Cross-Date vs Híbrido
    piv = res_df.groupby(["campaign", "strategy"])["abs_err_alarm"].mean().unstack()
    global_row = res_df.groupby("strategy")["abs_err_alarm"].mean()
    piv.loc["GLOBAL (46)"] = global_row
    order_rows = ["Sep9", "Sep23", "Oct30", "Nov18", "Dec2", "GLOBAL (46)"]
    piv = piv.loc[order_rows]

    strats_show = [
        "1_Modelo_Por_Data",
        "2_Modelo_Global_46",
        "3_Modelo_Cluster_CrossDate",
        "4_Vizinhos_CrossDate_K10",
        "6_Propria_Data_mais_6Vizinhos",
        "7_So_Outras_Datas_Top10",
    ]
    fig, ax = plt.subplots(figsize=(14.5, 6))
    x = np.arange(len(order_rows))
    w = 0.13
    pal = ["#111827", "#6b7280", "#f59e0b", "#2563eb", "#16a34a", "#ec4899"]
    for i, st in enumerate(strats_show):
        vals = [float(piv.loc[r, st]) for r in order_rows]
        ax.bar(x + (i - 2.5) * w, vals, width=w, color=pal[i], alpha=0.9, label=st)
    ax.set_xticks(x)
    ax.set_xticklabels(order_rows, fontsize=10, fontweight="bold")
    ax.set_ylabel("MAE de Alarme Simétrico (min)")
    ax.set_title("Modelo Por Data vs Agrupamento/Vizinhos Cross-Date (LOO Estritamente Causal nas 46 Séries)", fontsize=12.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_GRAFICOS / "comparacao_por_data_vs_cross_date.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_CLUST.mkdir(parents=True, exist_ok=True)
    OUT_GRAFICOS.mkdir(parents=True, exist_ok=True)

    camps = load_all_campaigns()
    records = []
    for cname in ["Sep9", "Sep23", "Oct30", "Nov18", "Dec2"]:
        for tr in camps[cname]:
            t_rel, p_sm, t_plate, cut_rel, ch = get_primary_series_causal(tr)
            records.append(
                {
                    "trial": tr,
                    "full_id": tr.full_id,
                    "campaign": cname,
                    "trial_id": tr.trial_id,
                    "channel": ch,
                    "t_rel": t_rel,
                    "p_sm": p_sm,
                    "t_plate": t_plate,
                    "cut_rel": cut_rel,
                    "sig_12m": causal_prefix_signature(t_rel, p_sm, 12.0),
                    "sig_full": full_kinetic_signature(t_rel, p_sm, cut_rel),
                }
            )

    print(f"Carregadas {len(records)} séries das 5 campanhas.", flush=True)
    clust_df, dist_12, dist_full, Z_12 = run_exploratory_clustering(records)

    print("\n=== TABELA CRUZADA: CLUSTER CAUSAL [1-12 min] x DATA ===")
    ct12 = pd.crosstab(clust_df["cluster_causal_12m"], clust_df["campaign"], margins=True)
    print(ct12.to_string())

    print("\n=== TABELA CRUZADA: CLUSTER FORMA COMPLETA [0-corte] x DATA ===")
    ctf = pd.crosstab(clust_df["cluster_forma_completa"], clust_df["campaign"], margins=True)
    print(ctf.to_string())

    print("\n=== EXEMPLOS DE PARES MAIS PARECIDOS ENTRE DATAS DIFERENTES (Forma Causal 1-12 min) ===")
    top_pairs = clust_df.sort_values("dist_12m_outra_data").head(12)
    print(
        top_pairs[["full_id", "cut_rel", "vizinho_12m_outra_data", "cut_vizinho_12m_outra_data", "dist_12m_outra_data"]].to_string(index=False)
    )

    print("\nRodando benchmark causal (LOO nas 46 séries): Por Data vs Cluster Cross-Date vs Vizinhos...", flush=True)
    res_df = run_causal_modeling_comparison(records, dist_12)

    print("\n=== MAE DE ALARME (min) POR CAMPANHA E ESTRATÉGIA ===")
    piv_al = res_df.groupby(["campaign", "strategy"])["abs_err_alarm"].mean().unstack()
    piv_al.loc["GLOBAL_46"] = res_df.groupby("strategy")["abs_err_alarm"].mean()
    print(piv_al.loc[["Sep9", "Sep23", "Oct30", "Nov18", "Dec2", "GLOBAL_46"]].round(2).to_string())

    print("\n=== MAE A -2 MIN DO CORTE (min) POR CAMPANHA E ESTRATÉGIA ===")
    piv_h2 = res_df.groupby(["campaign", "strategy"])["mae_h2"].mean().unstack()
    piv_h2.loc["GLOBAL_46"] = res_df.groupby("strategy")["mae_h2"].mean()
    print(piv_h2.loc[["Sep9", "Sep23", "Oct30", "Nov18", "Dec2", "GLOBAL_46"]].round(2).to_string())

    piv_al.to_csv(OUT_CLUST / "mae_alarm_por_data_vs_cross_date.csv")
    piv_h2.to_csv(OUT_CLUST / "mae_h2_por_data_vs_cross_date.csv")

    generate_plots(records, clust_df, dist_12, Z_12, res_df)
    print(f"\nConcluído! Resultados em {OUT_CLUST} e gráficos em {OUT_GRAFICOS}")


if __name__ == "__main__":
    main()
