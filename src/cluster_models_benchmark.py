"""Benchmark estritamente causal e 100% AGNÓSTICO À DATA de modelos especializados por cluster.

Nenhuma etapa (clustering, roteamento causal de teste, treinamento ou calibração de intervalo)
utiliza o rótulo de data/campanha. Os clusters são formados puramente pela dinâmica do sinal
nos ensaios de treino (LOO nas 46 séries), e o ensaio de teste é atribuído causalmente pelo
seu prefixo observado até t_now.

Avalia 2 definições de clustering sem data (K=4):
  - Ward_Cinetico: 18 features cinéticas invariantes de escala (t <= 12 min)
  - Ward_Sinal_Completo: 18 features cinéticas + amplitude relativa real observada (t <= 12 min)

E 7 algoritmos operando sobre os clusters:
  1. Cluster_Relogio_Fixo
  2. Cluster_Limiar_Optico
  3. Cluster_Huber_DirectCut
  4. Cluster_Huber_Onset
  5. Cluster_KNN_Trajetoria
  6. Cluster_Hibrido_Huber_KNN
  7. Cluster_MixtureOfExperts_Soft (mistura suave dos 4 especialistas de cluster)
"""

from __future__ import annotations

from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.algorithms import ShrinkingIntervalCalibrator, _causal_slope
from src.cross_date_clustering import (
    extract_scale_invariant_causal_features,
    get_primary_series_causal,
    zscore_shape,
)
from src.data_loader import ROOT, load_all_campaigns


OUT_DIR = ROOT / "output" / "cluster_models"
OUT_GRAFICOS = ROOT / "gráficos"

CLUSTER_COLORS = {1: "#2563eb", 2: "#16a34a", 3: "#f59e0b", 4: "#dc2626"}


def extract_cluster_routing_vector(t_rel: np.ndarray, p_sm: np.ndarray, t_now: float, include_amplitude: bool) -> np.ndarray:
    """Vetor estritamente causal usado para agrupar e rotear uma série (sem usar data!)."""
    f = extract_scale_invariant_causal_features(t_rel, p_sm, t_now)
    if not include_amplitude:
        return f
    m = t_rel <= t_now + 1e-9
    p = p_sm[m]
    t = t_rel[m]
    amp_now = float(p[-1] - 1.0)
    amp_max = float(np.max(p) - 1.0)
    raw_slope_3m = _causal_slope(t, p, 3.0) if len(t) >= 2 else 0.0
    raw_slope_6m = _causal_slope(t, p, 6.0) if len(t) >= 2 else 0.0
    # Reforça peso da amplitude física + velocidade real para separar regimes sem precisar de data
    extra = np.asarray([amp_now, amp_max, np.log1p(max(0.0, amp_max)), raw_slope_3m, raw_slope_6m], dtype=float)
    return np.concatenate([f, extra])


def detect_onset_primary_causal(t_rel: np.ndarray, p_sm: np.ndarray, t_now: float) -> tuple[bool, float]:
    """Detecta despertar causal do canal primário (invariante ao ganho: >= 20% do aumento típico ou +3% relativo)."""
    m = (t_rel >= 1.5) & (t_rel <= t_now + 1e-9)
    if m.sum() < 4:
        return False, float(t_now)
    t_m = t_rel[m]
    p_m = p_sm[m]
    # Despertar adaptativo causal: +3% acima do baseline (funciona tanto em Sep9/Oct30 +11% quanto Nov18/Dec2 +95%)
    above = p_m >= 1.03
    cnt = 0
    for i, fl in enumerate(above):
        if fl:
            cnt += 1
            if cnt >= 3:
                return True, float(t_m[i - 2])
        else:
            cnt = 0
    return False, float(t_now)


def extract_model_features(t_rel: np.ndarray, p_sm: np.ndarray, t_now: float, include_amplitude: bool, use_onset: bool) -> np.ndarray:
    base = extract_cluster_routing_vector(t_rel, p_sm, t_now, include_amplitude=include_amplitude)
    if not use_onset:
        return base
    found, t_on = detect_onset_primary_causal(t_rel, p_sm, t_now)
    t_since = max(0.0, t_now - t_on) if found else 0.0
    return np.concatenate([base, np.asarray([1.0 if found else 0.0, t_on, t_since], dtype=float)])


def build_records() -> list[dict]:
    camps = load_all_campaigns()
    records = []
    for cname in ["Sep9", "Sep23", "Oct30", "Nov18", "Dec2"]:
        for tr in camps[cname]:
            t_rel, p_sm, t_plate, cut_rel, ch = get_primary_series_causal(tr)
            # Pré-computar grade de treino (1.0 min) e grade de teste causal (0.5 min)
            t_tr_grid = [float(tq) for tq in np.arange(4.0, cut_rel + 1e-6, 1.0) if (t_rel <= tq).sum() >= 4]
            t_end = min(float(t_rel[-1]), cut_rel + 4.0)
            t_ev_grid = [float(tq) for tq in np.arange(4.0, t_end + 1e-6, 0.5) if (t_rel <= tq).sum() >= 4]

            idx_cut = int(np.argmin(np.abs(t_rel - cut_rel)))
            p_at_cut = float(p_sm[idx_cut])

            rec = {
                "full_id": tr.full_id,
                "campaign": cname,  # usado APENAS no relatório descritivo final, NUNCA no modelo/cluster!
                "t_rel": t_rel,
                "p_sm": p_sm,
                "cut_rel": cut_rel,
                "p_at_cut": p_at_cut,
                "t_tr": np.asarray(t_tr_grid, dtype=float),
                "t_ev": np.asarray(t_ev_grid, dtype=float),
            }
            # Pré-computar vetores para ambos os modos de clustering (sem amplitude vs com amplitude)
            for mode_name, inc_amp in [("Ward_Cinetico", False), ("Ward_Sinal_Completo", True)]:
                rec[f"route12_{mode_name}"] = extract_cluster_routing_vector(t_rel, p_sm, 12.0, include_amplitude=inc_amp)
                rec[f"Xtr_{mode_name}"] = np.asarray(
                    [extract_model_features(t_rel, p_sm, tq, inc_amp, False) for tq in t_tr_grid], dtype=float
                )
                rec[f"Xev_{mode_name}"] = np.asarray(
                    [extract_model_features(t_rel, p_sm, tq, inc_amp, False) for tq in t_ev_grid], dtype=float
                )
                rec[f"Xtr_on_{mode_name}"] = np.asarray(
                    [extract_model_features(t_rel, p_sm, tq, inc_amp, True) for tq in t_tr_grid], dtype=float
                )
                rec[f"Xev_on_{mode_name}"] = np.asarray(
                    [extract_model_features(t_rel, p_sm, tq, inc_amp, True) for tq in t_ev_grid], dtype=float
                )
                rec[f"on_tr_{mode_name}"] = [detect_onset_primary_causal(t_rel, p_sm, tq) for tq in t_tr_grid]
                rec[f"on_ev_{mode_name}"] = [detect_onset_primary_causal(t_rel, p_sm, tq) for tq in t_ev_grid]
                rec[f"p_ev_{mode_name}"] = np.interp(t_ev_grid, t_rel, p_sm)
            records.append(rec)
    return records


def fit_cluster_expert_huber(records: list[dict], member_ids: list[int], mode_name: str, use_onset: bool = False):
    X_list, y_list, w_list = [], [], []
    key_x = f"Xtr_on_{mode_name}" if use_onset else f"Xtr_{mode_name}"
    for idx in member_ids:
        r = records[idx]
        X_list.append(r[key_x])
        if use_onset:
            y_vals = [
                (r["cut_rel"] - t_on) if found else r["cut_rel"]
                for found, t_on in r[f"on_tr_{mode_name}"]
            ]
            y_list.append(np.asarray(y_vals, dtype=float))
        else:
            y_list.append(np.full(len(r["t_tr"]), r["cut_rel"], dtype=float))
        rem = np.maximum(0.0, r["cut_rel"] - r["t_tr"])
        w_list.append(np.where(rem <= 10.0, 1.5, 1.0))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = make_pipeline(StandardScaler(), HuberRegressor(alpha=20.0, epsilon=1.35, max_iter=1200))
        model.fit(np.vstack(X_list), np.concatenate(y_list), huberregressor__sample_weight=np.concatenate(w_list))
    return model


def predict_expert_huber(model, rec: dict, mode_name: str, use_onset: bool = False) -> np.ndarray:
    key_x = f"Xev_on_{mode_name}" if use_onset else f"Xev_{mode_name}"
    raw = model.predict(rec[key_x])
    if not use_onset:
        return raw
    out = np.empty_like(raw)
    for i, (found, t_on) in enumerate(rec[f"on_ev_{mode_name}"]):
        out[i] = (t_on + raw[i]) if found else raw[i]
    return out


def predict_expert_knn(records: list[dict], member_ids: list[int], rec_test: dict, include_amplitude: bool, k: int = 5) -> np.ndarray:
    """KNN causal de trajetórias usando apenas membros do cluster."""
    t_full, p_full = rec_test["t_rel"], rec_test["p_sm"]
    t_ev = rec_test["t_ev"]
    out = np.empty(len(t_ev), dtype=float)
    for idx_t, t_now in enumerate(t_ev):
        grid = np.linspace(max(0.5, t_full[0]), t_now, 16)
        yq = np.interp(grid, t_full, p_full)
        zq = zscore_shape(yq)
        amp_q = float(yq[-1] - 1.0)
        dists, cuts = [], []
        for mid in member_ids:
            rm = records[mid]
            ym = np.interp(grid, rm["t_rel"], rm["p_sm"])
            zm = zscore_shape(ym)
            d = float(np.sqrt(np.mean((zq - zm) ** 2)))
            if include_amplitude:
                d += 2.0 * abs(amp_q - float(ym[-1] - 1.0))
            dists.append(d + 1e-4)
            cuts.append(rm["cut_rel"])
        order = np.argsort(dists)[: min(k, len(dists))]
        w = np.array([1.0 / (dists[j] ** 2) for j in order])
        out[idx_t] = float(np.sum(w * np.array([cuts[j] for j in order])) / np.sum(w))
    return out


def predict_expert_threshold(records: list[dict], member_ids: list[int], rec_test: dict, mode_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Limiar físico causal calibrado nos membros do cluster."""
    p_target = float(np.median([records[m]["p_at_cut"] for m in member_ids]))
    med_cut = float(np.median([records[m]["cut_rel"] for m in member_ids]))
    t_ev = rec_test["t_ev"]
    p_ev = rec_test[f"p_ev_{mode_name}"]
    t_full, p_full = rec_test["t_rel"], rec_test["p_sm"]

    preds = np.empty(len(t_ev), dtype=float)
    alarms = np.zeros(len(t_ev), dtype=bool)
    span = max(p_target - 1.0, 0.04)
    for i, (t_now, p_now) in enumerate(zip(t_ev, p_ev)):
        if p_now >= p_target:
            preds[i] = t_now
            alarms[i] = True
            continue
        m = t_full <= t_now + 1e-9
        sl = _causal_slope(t_full[m], p_full[m], 2.5) if m.sum() >= 2 else 0.0
        prog = float(np.clip((p_now - 1.0) / span, 0.0, 1.2))
        if prog >= 0.25 and sl > 0.004:
            rem_kin = float(np.clip((p_target - p_now) / sl, 0.0, 20.0))
            w_k = float(np.clip((prog - 0.25) / 0.50, 0.0, 1.0))
            preds[i] = w_k * (t_now + rem_kin) + (1.0 - w_k) * max(t_now + 0.5, med_cut)
        else:
            preds[i] = max(t_now + 0.5, med_cut)
    return preds, alarms


def eval_stream(t_ev: np.ndarray, preds: np.ndarray, cut_rel: float, margin: float = 0.6,
                hard_alarms: np.ndarray | None = None, calibrator: ShrinkingIntervalCalibrator | None = None) -> dict:
    if hard_alarms is not None:
        trig = hard_alarms | ((preds - margin) <= t_ev)
    else:
        trig = (preds - margin) <= t_ev

    ia = np.where(trig)[0]
    ip = np.where(trig & (t_ev <= cut_rel + 1e-6))[0]
    pre_m = t_ev <= cut_rel + 1e-6

    if len(ia):
        alarm_min = float(t_ev[ia[0]])
        err = alarm_min - cut_rel
    else:
        alarm_min = float(preds[pre_m][-1]) if pre_m.any() else cut_rel + 20.0
        err = alarm_min - cut_rel

    pen = float(cut_rel - t_ev[ip[0]]) if len(ip) else 60.0
    miss = len(ip) == 0

    t_pre, p_pre = t_ev[pre_m], preds[pre_m]
    i5 = int(np.argmin(np.abs(t_pre - (cut_rel - 5.0))))
    i2 = int(np.argmin(np.abs(t_pre - (cut_rel - 2.0))))
    h5 = abs(float(p_pre[i5] - cut_rel)) if abs(t_pre[i5] - (cut_rel - 5.0)) <= 1.5 else np.nan
    h2 = abs(float(p_pre[i2] - cut_rel)) if abs(t_pre[i2] - (cut_rel - 2.0)) <= 1.5 else np.nan

    # Intervalo provável dinâmico e pré-alerta (se calibrator fornecido)
    cov_all, w15, w2, pre_ok, pre_lead = np.nan, np.nan, np.nan, np.nan, np.nan
    lows, highs = None, None
    if calibrator is not None and len(t_pre) > 0:
        rems = np.maximum(0.0, p_pre - t_pre)
        hws = np.array([calibrator.half_width(r) for r in rems])
        lows = np.maximum(t_pre, p_pre - hws)
        highs = p_pre + hws
        cov_all = float(np.mean((lows <= cut_rel) & (cut_rel <= highs)))
        i15 = int(np.argmin(np.abs(t_pre - (cut_rel - 15.0))))
        w15 = float(highs[i15] - lows[i15]) if abs(t_pre[i15] - (cut_rel - 15.0)) <= 2.0 else np.nan
        w2 = float(highs[i2] - lows[i2]) if abs(t_pre[i2] - (cut_rel - 2.0)) <= 1.5 else np.nan
        # Pré-alerta operacional: quando previsão pontual está a <= 4.0 min (evita disparos prematuros em clusters largos)
        pa_idx = np.where((p_pre - t_pre <= 4.0) | (lows <= t_pre + 1.5))[0]
        if len(pa_idx):
            pa_t = float(t_pre[pa_idx[0]])
            pre_lead = cut_rel - pa_t
            pre_ok = float(0.5 <= pre_lead <= 10.0)
        else:
            pre_ok = 0.0

    return {
        "alarm_min": alarm_min,
        "err": err,
        "abs_err": abs(err),
        "pen": pen,
        "miss": float(miss),
        "within_1m": float(abs(err) <= 1.0),
        "within_2m": float(abs(err) <= 2.0),
        "h5": h5,
        "h2": h2,
        "cov": cov_all,
        "w15": w15,
        "w2": w2,
        "pre_ok": pre_ok,
        "pre_lead": pre_lead,
        "preds": preds,
        "lows": lows,
        "highs": highs,
    }


def run_cluster_benchmark(records: list[dict], mode_name: str, include_amplitude: bool) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict]:
    """Executa LOO estritamente causal nos 46 ensaios usando SOMENTE clusters (zero data)."""
    n = len(records)

    # 1. Partição global de referência (apenas para nomear os clusters C1..C4 nos gráficos/tabelas;
    #    no LOO abaixo o clustering é REAJUSTADO do zero nos outros 45 ensaios em cada dobra!)
    R_all = StandardScaler().fit_transform(np.vstack([r[f"route12_{mode_name}"] for r in records]))
    Z_all = linkage(R_all, method="ward")
    global_cl = fcluster(Z_all, t=4, criterion="maxclust")

    # Ordenar IDs dos clusters por tempo médio de corte crescente (C1 = mais rápido .. C4 = mais lento) para leitura clara
    cl_means = {c: np.mean([records[i]["cut_rel"] for i in range(n) if global_cl[i] == c]) for c in range(1, 5)}
    remap = {old: new_i + 1 for new_i, old in enumerate(sorted(cl_means, key=lambda c: cl_means[c]))}
    global_cl = np.array([remap[c] for c in global_cl], dtype=int)

    print(f"\n================ MODO DE CLUSTERING (SEM DATA): {mode_name} ================", flush=True)
    for c in range(1, 5):
        idxs = [i for i in range(n) if global_cl[i] == c]
        cuts = [records[i]["cut_rel"] for i in idxs]
        comp = pd.Series([records[i]["campaign"] for i in idxs]).value_counts().to_dict()
        print(f"  Cluster {c}: n={len(idxs):2d} | corte={np.mean(cuts):4.1f} ± {np.std(cuts):3.1f}m | composição(ref)={comp}", flush=True)

    # 2. LOO estritamente causal (em cada dobra i, reajusta Ward nos outros 45 e roteia i causalmente!)
    rows = []
    saved_trajs = {}  # para plotar o melhor algoritmo por cluster
    for i in range(n):
        others = [j for j in range(n) if j != i]
        sc = StandardScaler().fit(np.vstack([records[j][f"route12_{mode_name}"] for j in others]))
        Fo = sc.transform(np.vstack([records[j][f"route12_{mode_name}"] for j in others]))
        fi = sc.transform([records[i][f"route12_{mode_name}"]])[0]

        Zo = linkage(Fo, method="ward")
        clo = fcluster(Zo, t=4, criterion="maxclust")

        # Montar grupos válidos e distâncias causais do ensaio i a cada centroide
        clusters_map: dict[int, list[int]] = {}
        centroids: dict[int, np.ndarray] = {}
        dists_c: dict[int, float] = {}
        for cid in np.unique(clo):
            m_pos = [k for k, c in enumerate(clo) if c == cid]
            members = [others[k] for k in m_pos]
            if len(members) < 2:
                continue
            clusters_map[int(cid)] = members
            centroids[int(cid)] = Fo[m_pos].mean(axis=0)
            dists_c[int(cid)] = float(np.linalg.norm(fi - centroids[int(cid)]))

        best_cid = min(dists_c, key=lambda c: dists_c[c])
        cl_members = clusters_map[best_cid]

        # Pesos softmax para Mixture of Experts (suave entre os 4 clusters!)
        d_vals = np.array([dists_c[c] for c in clusters_map])
        tau = max(1.0, float(np.median(d_vals)) * 0.5)
        w_soft_arr = np.exp(-(d_vals - d_vals.min()) / tau)
        w_soft_arr /= w_soft_arr.sum()
        soft_weights = {c: float(w) for c, w in zip(clusters_map.keys(), w_soft_arr)}

        rec_i = records[i]
        t_ev = rec_i["t_ev"]
        cut_i = rec_i["cut_rel"]

        # Calibrador conformal interno rápido no cluster (resíduos in-cluster LOO do Huber para calibrar intervalo)
        rem_cal, err_cal = [], []
        if len(cl_members) >= 4:
            for k_val in range(min(len(cl_members), 6)):
                v_id = cl_members[k_val]
                in_tr = [m for m in cl_members if m != v_id]
                mh = fit_cluster_expert_huber(records, in_tr, mode_name, use_onset=False)
                pv = predict_expert_huber(mh, records[v_id], mode_name, use_onset=False)
                rv = records[v_id]
                pre = rv["t_ev"] <= rv["cut_rel"] + 1e-6
                for tq, pq in zip(rv["t_ev"][pre][::3], pv[pre][::3]):
                    rem_cal.append(max(0.0, pq - tq))
                    err_cal.append(abs(rv["cut_rel"] - pq))
        cal = ShrinkingIntervalCalibrator(target_coverage=0.80)
        cal.fit(np.asarray(rem_cal), np.asarray(err_cal))

        # 1. Relógio Fixo do Cluster
        med_c = float(np.median([records[m]["cut_rel"] for m in cl_members]))
        p_clock = np.full(len(t_ev), med_c, dtype=float)

        # 2. Limiar Óptico do Cluster
        p_thresh, a_thresh = predict_expert_threshold(records, cl_members, rec_i, mode_name)

        # 3. Huber DirectCut do Cluster
        m_huber = fit_cluster_expert_huber(records, cl_members, mode_name, use_onset=False)
        p_huber = predict_expert_huber(m_huber, rec_i, mode_name, use_onset=False)

        # 4. Huber + Onset do Cluster
        m_onset = fit_cluster_expert_huber(records, cl_members, mode_name, use_onset=True)
        p_onset = predict_expert_huber(m_onset, rec_i, mode_name, use_onset=True)

        # 5. KNN Trajetória do Cluster
        p_knn = predict_expert_knn(records, cl_members, rec_i, include_amplitude=include_amplitude, k=5)

        # 6. Híbrido Huber + KNN do Cluster
        p_hyb = 0.75 * p_huber + 0.25 * p_knn

        # 7. Mixture of Experts Soft (combina os especialistas Huber+KNN de TODOS os 4 clusters por proximidade causal!)
        p_moe = np.zeros(len(t_ev), dtype=float)
        for cid, members in clusters_map.items():
            w_c = soft_weights[cid]
            if w_c < 0.02:
                continue
            mh_c = fit_cluster_expert_huber(records, members, mode_name, use_onset=False)
            ph_c = predict_expert_huber(mh_c, rec_i, mode_name, use_onset=False)
            pk_c = predict_expert_knn(records, members, rec_i, include_amplitude=include_amplitude, k=4)
            p_moe += w_c * (0.75 * ph_c + 0.25 * pk_c)

        algo_outputs = [
            ("1_Cluster_Relogio_Fixo", p_clock, 0.0, None),
            ("2_Cluster_Limiar_Optico", p_thresh, 0.0, a_thresh),
            ("3_Cluster_Huber_DirectCut", p_huber, 0.6, None),
            ("4_Cluster_Huber_Onset", p_onset, 0.6, None),
            ("5_Cluster_KNN_Trajetoria", p_knn, 0.4, None),
            ("6_Cluster_Hibrido_Huber_KNN", p_hyb, 0.6, None),
            ("7_Cluster_MoE_Soft_4Clusters", p_moe, 0.6, None),
        ]

        for aname, preds, margin, hard_a in algo_outputs:
            ev = eval_stream(t_ev, preds, cut_i, margin=margin, hard_alarms=hard_a, calibrator=cal)
            rows.append(
                {
                    "mode": mode_name,
                    "algo": aname,
                    "cluster": int(global_cl[i]),
                    "full_id": rec_i["full_id"],
                    "campaign": rec_i["campaign"],
                    "cut_rel": cut_i,
                    "alarm_min": ev["alarm_min"],
                    "err": ev["err"],
                    "abs_err": ev["abs_err"],
                    "pen": ev["pen"],
                    "miss": ev["miss"],
                    "within_1m": ev["within_1m"],
                    "within_2m": ev["within_2m"],
                    "h5": ev["h5"],
                    "h2": ev["h2"],
                    "cov": ev["cov"],
                    "w15": ev["w15"],
                    "w2": ev["w2"],
                    "pre_ok": ev["pre_ok"],
                    "pre_lead": ev["pre_lead"],
                }
            )
            if aname == "7_Cluster_MoE_Soft_4Clusters":
                saved_trajs[rec_i["full_id"]] = {
                    "cluster": int(global_cl[i]),
                    "full_id": rec_i["full_id"],
                    "cut_rel": cut_i,
                    "t_ev": t_ev,
                    "ev": ev,
                }

    pt_df = pd.DataFrame(rows)
    sum_by_cluster = (
        pt_df.groupby(["algo", "cluster"])
        .agg(
            n=("abs_err", "count"),
            mae=("abs_err", "mean"),
            bias=("err", "mean"),
            h5=("h5", "mean"),
            h2=("h2", "mean"),
            within_1m=("within_1m", lambda s: s.mean() * 100),
            within_2m=("within_2m", lambda s: s.mean() * 100),
            miss=("miss", lambda s: s.mean() * 100),
            pen=("pen", "mean"),
            cov=("cov", lambda s: s.mean() * 100),
            w15=("w15", "mean"),
            w2=("w2", "mean"),
            pre_ok=("pre_ok", lambda s: s.mean() * 100),
        )
        .reset_index()
    )

    global_sum = (
        pt_df.groupby("algo")
        .agg(
            mae=("abs_err", "mean"),
            bias=("err", "mean"),
            h5=("h5", "mean"),
            h2=("h2", "mean"),
            within_1m=("within_1m", lambda s: s.mean() * 100),
            within_2m=("within_2m", lambda s: s.mean() * 100),
            miss=("miss", lambda s: s.mean() * 100),
            pen=("pen", "mean"),
            cov=("cov", lambda s: s.mean() * 100),
            w15=("w15", "mean"),
            w2=("w2", "mean"),
            pre_ok=("pre_ok", lambda s: s.mean() * 100),
        )
        .sort_values("mae")
    )
    print(f"\n  --- RESUMO GLOBAL 46 SÉRIES ({mode_name}, 100% SEM DATA) ---")
    print(global_sum.round(2).to_string())

    piv_cl = pt_df.groupby(["cluster", "algo"])["abs_err"].mean().unstack()
    print(f"\n  --- MAE (min) POR CLUSTER ({mode_name}) ---")
    print(piv_cl.round(2).to_string())

    return pt_df, sum_by_cluster, global_cl, saved_trajs


def generate_plots(pt_best: pd.DataFrame, mode_label: str, saved_trajs: dict) -> None:
    # Gráfico 1: Comparação dos 7 algoritmos dentro de cada Cluster (C1..C4) e Global
    piv = pt_best.groupby(["cluster", "algo"])["abs_err"].mean().unstack()
    piv.loc["GLOBAL (46)"] = pt_best.groupby("algo")["abs_err"].mean()
    algos = list(piv.columns)

    fig, axes = plt.subplots(1, 5, figsize=(19, 5.2), sharey=True)
    panels = [1, 2, 3, 4, "GLOBAL (46)"]
    for ax, p in zip(axes, panels):
        vals = piv.loc[p].sort_values()
        y = np.arange(len(vals))
        cols = ["#16a34a" if idx == 0 else ("#dc2626" if "Relogio" in nm else "#2563eb") for idx, nm in enumerate(vals.index)]
        ax.barh(y, vals.values, color=cols, alpha=0.88)
        ax.set_yticks(y)
        ax.set_yticklabels(vals.index, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("MAE (min)")
        title_p = f"Cluster {p}" if isinstance(p, int) else p
        ax.set_title(title_p, fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)
        for i, v in enumerate(vals.values):
            ax.text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=7.8)
    fig.suptitle(f"Desempenho dos 7 Algoritmos Por Cluster (100% Sem Usar Data) — {mode_label}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_GRAFICOS / "cluster_algoritmos_comparacao_por_cluster.png", dpi=150)
    plt.close(fig)

    # Gráfico 2: Real vs Previsto das 46 séries coloridas por CLUSTER (top 4 algoritmos)
    top4 = pt_best.groupby("algo")["abs_err"].mean().sort_values().head(4).index.tolist()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.5))
    for ax, aname in zip(axes.flat, top4):
        sub = pt_best[pt_best["algo"] == aname]
        mae = sub["abs_err"].mean()
        lo, hi = 12.0, 46.0
        g = np.linspace(lo, hi, 50)
        ax.fill_between(g, g - 2.0, g + 2.0, color="#93c5fd", alpha=0.22, label="±2 min")
        ax.plot(g, g, "r--", linewidth=1.3, label="Previsto = Real")
        for c in range(1, 5):
            sc = sub[sub["cluster"] == c]
            ax.scatter(
                sc["cut_rel"],
                sc["alarm_min"],
                s=65,
                color=CLUSTER_COLORS[c],
                edgecolor="white",
                linewidth=0.7,
                label=f"Cluster {c} (MAE {sc['abs_err'].mean():.2f}m)",
                zorder=5,
            )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{aname} | MAE Global = {mae:.2f} min", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Tempo de Corte Real (min)")
        ax.set_ylabel("Tempo Previsto (min)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Tempo Real vs Previsto nas 46 Séries Agrupadas por Cluster (Sem Data) — {mode_label}", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_GRAFICOS / "cluster_real_vs_previsto_46_series.png", dpi=150)
    plt.close(fig)

    # Gráfico 3: Trajetórias com intervalo provável que encolhe (2 exemplos por cluster = 8 painéis)
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.5))
    chosen = []
    for c in range(1, 5):
        c_items = [v for v in saved_trajs.values() if v["cluster"] == c]
        c_items.sort(key=lambda x: x["ev"]["abs_err"])
        # Pega o melhor e o mediano de cada cluster
        if c_items:
            chosen.append(c_items[0])
            chosen.append(c_items[len(c_items) // 2])
    for idx, item in enumerate(chosen[:8]):
        ax = axes[idx // 4][idx % 4]
        t_ev = item["t_ev"]
        cut = item["cut_rel"]
        ev = item["ev"]
        pre = t_ev <= cut + 1e-6
        t_p = t_ev[pre]
        p_p = ev["preds"][pre]
        if ev["lows"] is not None:
            ax.fill_between(t_p, ev["lows"], ev["highs"], color=CLUSTER_COLORS[item["cluster"]], alpha=0.20, label="Intervalo 80%")
        ax.plot(t_p, p_p, color=CLUSTER_COLORS[item["cluster"]], linewidth=1.8, label="Previsão MoE")
        ax.axhline(cut, color="#111827", linestyle="--", linewidth=1.4, label=f"Corte ({cut:.1f}m)")
        ax.plot(t_p, t_p, color="gray", linestyle=":", linewidth=1.0)
        ax.axvline(ev["alarm_min"], color="#16a34a", linestyle="-.", linewidth=1.4, label=f"Alarme ({ev['alarm_min']:.1f}m)")
        ax.set_title(f"Cluster {item['cluster']} | {item['full_id']} | err={ev['err']:+.2f}m", fontsize=9, fontweight="bold")
        ax.set_xlabel("t_rel (min)", fontsize=8.5)
        ax.set_ylabel("Corte previsto (min)", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"Trajetórias + Intervalos Dinâmicos por Cluster (MoE Soft — 100% Sem Data)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_GRAFICOS / "cluster_intervalos_melhor_modelo.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_GRAFICOS.mkdir(parents=True, exist_ok=True)

    print("Construindo base unificada das 46 séries (100% agnóstica à data)...", flush=True)
    records = build_records()

    pt_cin, sum_cin, _, traj_cin = run_cluster_benchmark(records, "Ward_Cinetico", include_amplitude=False)
    pt_amp, sum_amp, _, traj_amp = run_cluster_benchmark(records, "Ward_Sinal_Completo", include_amplitude=True)

    all_pt = pd.concat([pt_cin, pt_amp], ignore_index=True)
    all_sum = pd.concat([sum_cin.assign(mode="Ward_Cinetico"), sum_amp.assign(mode="Ward_Sinal_Completo")], ignore_index=True)
    all_pt.to_csv(OUT_DIR / "cluster_models_per_trial.csv", index=False)
    all_sum.to_csv(OUT_DIR / "cluster_models_by_cluster.csv", index=False)

    # Escolher o modo com menor MAE global para os gráficos principais
    best_cin = pt_cin.groupby("algo")["abs_err"].mean().min()
    best_amp = pt_amp.groupby("algo")["abs_err"].mean().min()
    if best_amp <= best_cin:
        generate_plots(pt_amp, "Ward_Sinal_Completo (Cinética + Amplitude Física)", traj_amp)
    else:
        generate_plots(pt_cin, "Ward_Cinetico (Cinética Pura)", traj_cin)

    print(f"\nConcluído! Melhor MAE global sem usar data: Ward_Cinetico={best_cin:.2f}m | Ward_Sinal_Completo={best_amp:.2f}m")


if __name__ == "__main__":
    main()
