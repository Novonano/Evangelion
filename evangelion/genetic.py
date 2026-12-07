"""Modo evolutivo por Algoritmo Genético (GA) para otimização conjunta de
Pré-processamento + Modelo + Features + Hiperparâmetros + Fusão + Margem.

Garantias de rigor:
  - Cache causal de pré-processamento por PrepSpec (permite avaliar ~1.000+ genomas em 1-3 min).
  - Fitness evolutivo regularizado por complexidade + estabilidade entre dobras.
  - Os Top finalistas do GA são reavaliados como objetos standalone `GeneticPipelineModel`
    exatamente pela MESMA função de validação e guarda de causalidade do `RecipeRouter`.
  - O campeão genético só substitui o vencedor do Router Padrão se superá-lo nas mesmas normas.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Callable
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evangelion.io_loader import SeriesTrial
from evangelion.models import (
    EvangelionModel,
    M1PhysicalThreshold,
    M3TrajectoryKNN,
    detect_onset_causal,
    extract_features_causal,
)
from evangelion.preprocessing import PrepSpec, preprocess_series_causal
from evangelion.profiler import RecipeProfile


# Espaço discreto de genes ordenados (permite mutação local guiada!)
GENE_SPACE: dict[str, list[Any]] = {
    "despike": [True, False],
    "baseline_window": [(0.15, 0.75), (0.5, 1.5), (1.0, 3.0)],
    "norm_mode": ["ratio", "log_ratio"],
    "smoother": ["sma_0.5", "sma_0.8", "sma_1.2", "local_linear_1.0"],
    "model_family": ["limiar", "huber", "ridge", "knn", "huber_onset"],
    "feature_subset": ["compact", "full"],
    "target_mode": ["direct_cut", "remaining"],
    "alpha": [2.0, 5.0, 10.0, 20.0, 40.0, 80.0],
    "epsilon": [1.10, 1.20, 1.35, 1.50],
    "near_cut_weight": [1.0, 1.5, 2.5],
    "train_t_min": [4.0, 6.0, 8.0],
    "onset_frac": [0.06, 0.10, 0.15],
    "knn_blend": [0.0, 0.15, 0.30, 0.45],
    "phys_blend": [0.0, 0.20, 0.35],
    "knn_k": [3, 4, 5],
    "margin_min": [0.0, 0.25, 0.50, 0.70, 0.90],
}


@dataclass(frozen=True)
class PipelineGenome:
    despike: bool = True
    baseline_window: tuple[float, float] = (0.5, 1.5)
    norm_mode: str = "log_ratio"
    smoother: str = "sma_0.8"
    model_family: str = "huber"
    feature_subset: str = "compact"
    target_mode: str = "direct_cut"
    alpha: float = 40.0
    epsilon: float = 1.35
    near_cut_weight: float = 1.5
    train_t_min: float = 4.0
    onset_frac: float = 0.10
    knn_blend: float = 0.0
    phys_blend: float = 0.0
    knn_k: int = 4
    margin_min: float = 0.65

    def to_prep_spec(self, primary_channel: str) -> PrepSpec:
        bw = self.baseline_window
        tag = f"GA_{self.norm_mode}_{self.smoother}_b{bw[0]}_{bw[1]}{'_raw' if not self.despike else ''}"
        return PrepSpec(
            name=tag,
            primary_channel=primary_channel,
            baseline_window=bw,
            norm_mode=self.norm_mode,
            smoother=self.smoother,
            despike=self.despike,
        )

    def complexity_score(self) -> float:
        """Penalidade suave de complexidade (MDL/Occam) usada no fitness do GA."""
        c = 0.0
        if self.model_family == "limiar":
            c += 0.5
        elif self.model_family == "knn":
            c += 1.5
        elif self.model_family in {"huber", "ridge"}:
            c += 1.5 if self.feature_subset == "compact" else 2.8
        elif self.model_family == "huber_onset":
            c += 2.5 if self.feature_subset == "compact" else 3.5

        if self.alpha < 10.0 and self.model_family in {"huber", "ridge", "huber_onset"}:
            c += 0.6
        if self.knn_blend > 0.0 and self.model_family != "knn":
            c += 0.8
        if self.phys_blend > 0.0 and self.model_family != "limiar":
            c += 0.8
        return c

    def complexity_rank(self) -> int:
        """Rank inteiro de complexidade na mesma escala de M0..M6 do RecipeRouter."""
        if self.model_family == "limiar" and self.knn_blend == 0.0:
            return 1
        if self.model_family in {"huber", "ridge"} and self.feature_subset == "compact" and self.knn_blend == 0.0 and self.phys_blend == 0.0:
            return 2
        if self.model_family == "knn" and self.phys_blend == 0.0:
            return 3
        if self.phys_blend > 0.0 and self.knn_blend == 0.0 and self.feature_subset == "compact":
            return 4
        if self.model_family == "huber_onset":
            return 6
        return 5

    def short_id(self) -> str:
        parts = [f"GA_{self.model_family}"]
        if self.model_family in {"huber", "ridge", "huber_onset"}:
            parts.append(self.feature_subset[:4])
            parts.append("dir" if self.target_mode == "direct_cut" else "rem")
            parts.append(f"a{int(self.alpha)}")
        if self.knn_blend > 0.0:
            parts.append(f"k{int(self.knn_blend * 100)}")
        if self.phys_blend > 0.0:
            parts.append(f"p{int(self.phys_blend * 100)}")
        parts.append(self.norm_mode[:3])
        parts.append(self.smoother.replace("local_linear_", "ll").replace("sma_", "s"))
        parts.append(f"m{int(round(self.margin_min * 100))}")
        return "_".join(parts)


class GeneticPipelineModel(EvangelionModel):
    """Implementação standalone e estritamente causal de qualquer `PipelineGenome`."""

    def __init__(self, genome: PipelineGenome, primary_channel: str):
        prep = genome.to_prep_spec(primary_channel)
        super().__init__(prep, margin_min=genome.margin_min)
        self.genome = genome
        self.primary_channel = primary_channel
        self.name = genome.short_id()
        self.complexity_rank = genome.complexity_rank()
        self.reg = None
        self.knn: M3TrajectoryKNN | None = None
        self.phys: M1PhysicalThreshold | None = None

    def _fit_core(self, prepped) -> None:
        g = self.genome
        self.onset_delta = max(0.03, g.onset_frac * abs(self.p_target - 1.0))

        # Braço KNN se modelo for knn ou houver blend com knn
        if g.model_family == "knn" or g.knn_blend > 0.0:
            self.knn = M3TrajectoryKNN(self.prep_spec, k=min(g.knn_k, max(2, len(prepped))), margin_min=g.margin_min)
            self.knn._fit_core(prepped)

        # Braço físico se modelo for limiar ou houver blend físico
        if g.model_family == "limiar" or g.phys_blend > 0.0:
            self.phys = M1PhysicalThreshold(self.prep_spec)
            self.phys.median_cut_rel = self.median_cut_rel
            self.phys.p_target = self.p_target
            self.phys.p_sign = self.p_sign
            self.phys._fit_core(prepped)

        # Braço linear (huber, ridge, huber_onset)
        if g.model_family in {"huber", "ridge", "huber_onset"}:
            use_full = g.feature_subset == "full"
            use_on = g.model_family == "huber_onset"
            X, y, w = [], [], []
            for _, sub, info, t_cut in prepped:
                t_arr = sub["t_rel"].to_numpy(dtype=float)
                for t_q in np.arange(g.train_t_min, t_cut + 1e-6, 1.0):
                    end_i = int(np.searchsorted(t_arr, t_q, side="right"))
                    if end_i < 4:
                        continue
                    pref = sub.iloc[:end_i]
                    t_now = float(pref["t_rel"].iloc[-1])
                    f = extract_features_causal(
                        pref,
                        info,
                        self.p_target,
                        self.p_sign,
                        use_rgb_features=self.use_rgb_features,
                        full_rgb=use_full,
                        use_onset=use_on,
                        onset_delta=self.onset_delta,
                    )
                    rem = max(0.0, t_cut - t_now)
                    if use_on:
                        found, t_on = detect_onset_causal(pref, onset_delta=self.onset_delta, sign=self.p_sign)
                        tgt = (t_cut - t_on) if found else t_cut
                    elif g.target_mode == "remaining":
                        tgt = rem
                    else:
                        tgt = t_cut
                    X.append(f)
                    y.append(tgt)
                    w.append(g.near_cut_weight if rem <= 10.0 else 1.0)

            X_mat = np.asarray(X, dtype=float)
            y_vec = np.asarray(y, dtype=float)
            w_vec = np.asarray(w, dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if g.model_family == "ridge":
                    self.reg = make_pipeline(StandardScaler(), Ridge(alpha=g.alpha))
                    self.reg.fit(X_mat, y_vec, ridge__sample_weight=w_vec)
                else:
                    self.reg = make_pipeline(StandardScaler(), HuberRegressor(alpha=g.alpha, epsilon=g.epsilon, max_iter=1500))
                    self.reg.fit(X_mat, y_vec, huberregressor__sample_weight=w_vec)

    def _predict_rel(self, sub: pd.DataFrame, info: dict[str, float]) -> tuple[float, bool]:
        g = self.genome
        t_now = float(sub["t_rel"].iloc[-1])

        if g.model_family == "limiar":
            assert self.phys is not None
            pred_base, alarm_p = self.phys._predict_rel(sub, info)
            if g.knn_blend <= 0.0:
                return pred_base, alarm_p
            p_k, _ = self.knn._predict_rel(sub, info)
            pred = (1.0 - g.knn_blend) * pred_base + g.knn_blend * p_k
            return pred, ((pred - g.margin_min) <= t_now)

        if g.model_family == "knn":
            assert self.knn is not None
            pred_base, _ = self.knn._predict_rel(sub, info)
            if g.phys_blend > 0.0 and self.phys is not None:
                p_f, _ = self.phys._predict_rel(sub, info)
                pred_base = (1.0 - g.phys_blend) * pred_base + g.phys_blend * p_f
            return pred_base, ((pred_base - g.margin_min) <= t_now)

        # Linear (huber, ridge, huber_onset)
        use_full = g.feature_subset == "full"
        use_on = g.model_family == "huber_onset"
        f = extract_features_causal(
            sub,
            info,
            self.p_target,
            self.p_sign,
            use_rgb_features=self.use_rgb_features,
            full_rgb=use_full,
            use_onset=use_on,
            onset_delta=self.onset_delta,
        )
        raw = float(self.reg.predict([f])[0])
        if use_on:
            found, t_on = detect_onset_causal(sub, onset_delta=self.onset_delta, sign=self.p_sign)
            pred_lin = (t_on + raw) if found else raw
        elif g.target_mode == "remaining":
            pred_lin = t_now + max(0.0, raw)
        else:
            pred_lin = raw

        # Fusão normalizada (linear + knn_blend + phys_blend)
        w_k = g.knn_blend if self.knn is not None else 0.0
        w_p = g.phys_blend if self.phys is not None else 0.0
        w_l = max(0.20, 1.0 - w_k - w_p)
        tot = w_l + w_k + w_p
        pred = (w_l * pred_lin) / tot
        if w_k > 0.0 and self.knn is not None:
            pk, _ = self.knn._predict_rel(sub, info)
            pred += (w_k * pk) / tot
        if w_p > 0.0 and self.phys is not None:
            pf, _ = self.phys._predict_rel(sub, info)
            pred += (w_p * pf) / tot
        return float(pred), ((pred - g.margin_min) <= t_now)


class _PrepFeatureCache:
    """Cache causal pré-computado por PrepSpec para acelerar o GA em ~100x."""

    def __init__(self, trials: list[SeriesTrial], primary_channel: str):
        self.trials = trials
        self.primary_channel = primary_channel
        self.use_rgb = all(all(c in tr.channels for c in ("red", "green", "blue")) for tr in trials)
        self._cache: dict[tuple, dict[str, Any]] = {}

    def get(self, genome: PipelineGenome) -> dict[str, Any]:
        key = (genome.despike, genome.baseline_window, genome.norm_mode, genome.smoother)
        if key in self._cache:
            return self._cache[key]

        spec = genome.to_prep_spec(self.primary_channel)
        prepped = []
        p_cuts = []
        for tr in self.trials:
            sub, info = preprocess_series_causal(tr.df, spec)
            idx = int((sub["time_min"] - tr.cut_min).abs().idxmin())
            p_cuts.append(float(sub.loc[idx, "P_norm"]))
            prepped.append((tr, sub, info))

        p_ref = float(np.median(p_cuts)) if p_cuts else 1.2
        p_sign = 1.0 if p_ref >= 1.0 else -1.0

        entries: list[dict[str, Any]] = []
        for tr, sub, info in prepped:
            t_plate = float(info["t_plate"])
            cut_log = float(tr.cut_min)
            cut_rel = cut_log - t_plate
            t_arr = sub["time_min"].to_numpy(dtype=float)
            t_end = float(tr.df["time_min"].iloc[-1])
            t_sim_max = min(t_end, cut_log + 5.0)
            t_start = max(float(tr.df["time_min"].iloc[0]) + 4.0, t_plate + 2.0)

            t_qs, t_rels = [], []
            x_comp, x_full = [], []
            on_map: dict[float, list[tuple[bool, float]]] = {of: [] for of in GENE_SPACE["onset_frac"]}

            for t_q in np.arange(t_start, t_sim_max + 1e-9, 0.25):
                end_i = int(np.searchsorted(t_arr, t_q, side="right"))
                if end_i < 4:
                    continue
                pref = sub.iloc[:end_i]
                t_qs.append(float(t_q))
                t_rels.append(float(pref["t_rel"].iloc[-1]))
                x_comp.append(
                    extract_features_causal(pref, info, p_ref, p_sign, use_rgb_features=self.use_rgb, full_rgb=False, use_onset=False)
                )
                x_full.append(
                    extract_features_causal(pref, info, p_ref, p_sign, use_rgb_features=self.use_rgb, full_rgb=True, use_onset=False)
                )
                for of in GENE_SPACE["onset_frac"]:
                    od = max(0.03, of * abs(p_ref - 1.0))
                    on_map[of].append(detect_onset_causal(pref, onset_delta=od, sign=p_sign))

            entries.append(
                {
                    "trial": tr,
                    "sub": sub,
                    "info": info,
                    "t_plate": t_plate,
                    "cut_log": cut_log,
                    "cut_rel": cut_rel,
                    "t_q": np.asarray(t_qs, dtype=float),
                    "t_rel": np.asarray(t_rels, dtype=float),
                    "X_compact": np.asarray(x_comp, dtype=float),
                    "X_full": np.asarray(x_full, dtype=float),
                    "on_map": on_map,
                }
            )

        bundle = {"spec": spec, "p_ref": p_ref, "p_sign": p_sign, "entries": entries, "knn_cache": {}, "phys_cache": {}}
        self._cache[key] = bundle
        return bundle


class GeneticOptimizer:
    """Algoritmo Genético com cache causal, elitismo, torneio, crossover por bloco e trava de tempo."""

    def __init__(
        self,
        trials: list[SeriesTrial],
        profile: RecipeProfile,
        loo_splits: list,
        lodo_splits: list,
        objective_mode: str = "precisao",
        pop_size: int = 48,
        generations: int = 25,
        max_minutes: float = 10.0,
        seed: int = 42,
        show_all: bool = False,
        progress_callback: Callable[[str], None] | None = None,
    ):
        self.trials = trials
        self.profile = profile
        self.objective_mode = objective_mode
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.show_all = show_all
        self.progress_callback = progress_callback
        self.max_seconds = max(15.0, float(max_minutes) * 60.0)

        # Adaptação de orçamento para amostras muito pequenas (evita overfitting extremo)
        if profile.n_trials < 8:
            self.pop_size = min(pop_size, 24)
            self.generations = min(generations, 10)
        else:
            self.pop_size = pop_size
            self.generations = generations

        # Mapear splits para índices inteiros
        id_to_idx = {tr.trial_id: i for i, tr in enumerate(trials)}
        self.loo_idx = [([id_to_idx[t.trial_id] for t in trs], [id_to_idx[t.trial_id] for t in tst]) for trs, tst in loo_splits]
        self.lodo_idx = [([id_to_idx[t.trial_id] for t in trs], [id_to_idx[t.trial_id] for t in tst]) for trs, tst in lodo_splits]

        self.prep_cache = _PrepFeatureCache(trials, profile.primary_channel)
        self.eval_memo: dict[PipelineGenome, dict[str, float]] = {}

    def _allowed_space(self) -> dict[str, list[Any]]:
        space = {k: list(v) for k, v in GENE_SPACE.items()}
        if self.profile.n_trials < 8:
            space["feature_subset"] = ["compact"]
            space["model_family"] = ["limiar", "huber", "ridge", "knn"]
            space["alpha"] = [10.0, 20.0, 40.0, 80.0]
        if not self.profile.use_onset_candidates:
            space["model_family"] = [m for m in space["model_family"] if m != "huber_onset"]
        return space

    def _seed_genomes(self) -> list[PipelineGenome]:
        bw = self.profile.best_baseline_window
        seeds = [
            # Equivalentes aos candidatos do RecipeRouter Padrão
            PipelineGenome(True, bw, "log_ratio", "sma_0.8", "huber", "compact", "direct_cut", 40.0, 1.35, 1.5, 4.0, 0.10, 0.0, 0.0, 4, 0.70),
            PipelineGenome(True, bw, "ratio", "sma_0.8", "huber", "compact", "direct_cut", 40.0, 1.35, 1.5, 4.0, 0.10, 0.0, 0.0, 4, 0.70),
            PipelineGenome(True, bw, "ratio", "local_linear_1.0", "limiar", "compact", "direct_cut", 40.0, 1.35, 1.5, 4.0, 0.10, 0.0, 0.0, 4, 0.0),
            PipelineGenome(True, bw, "ratio", "sma_0.8", "knn", "compact", "direct_cut", 40.0, 1.35, 1.5, 4.0, 0.10, 0.0, 0.0, 4, 0.50),
            PipelineGenome(True, bw, "ratio", "local_linear_1.0", "huber", "compact", "direct_cut", 40.0, 1.35, 1.5, 4.0, 0.10, 0.0, 0.35, 4, 0.50),
            PipelineGenome(True, bw, "ratio", "sma_0.8", "ridge", "compact", "direct_cut", 20.0, 1.35, 1.5, 4.0, 0.10, 0.0, 0.0, 4, 0.50),
        ]
        if self.profile.n_trials >= 8:
            seeds.append(
                PipelineGenome(True, bw, "ratio", "sma_0.8", "huber", "full", "direct_cut", 10.0, 1.20, 1.5, 4.0, 0.10, 0.15, 0.0, 4, 0.70)
            )
        if self.profile.use_onset_candidates:
            seeds.append(
                PipelineGenome(True, bw, "ratio", "sma_0.8", "huber_onset", "compact", "direct_cut", 20.0, 1.35, 1.5, 4.0, 0.10, 0.0, 0.0, 4, 0.70)
            )
        return seeds

    def _random_genome(self, space: dict[str, list[Any]]) -> PipelineGenome:
        def pick(k: str):
            vals = space[k]
            return vals[int(self.rng.integers(0, len(vals)))]

        return PipelineGenome(
            despike=bool(pick("despike")),
            baseline_window=tuple(pick("baseline_window")),
            norm_mode=str(pick("norm_mode")),
            smoother=str(pick("smoother")),
            model_family=str(pick("model_family")),
            feature_subset=str(pick("feature_subset")),
            target_mode=str(pick("target_mode")),
            alpha=float(pick("alpha")),
            epsilon=float(pick("epsilon")),
            near_cut_weight=float(pick("near_cut_weight")),
            train_t_min=float(pick("train_t_min")),
            onset_frac=float(pick("onset_frac")),
            knn_blend=float(pick("knn_blend")),
            phys_blend=float(pick("phys_blend")),
            knn_k=int(pick("knn_k")),
            margin_min=float(pick("margin_min")),
        )

    def _crossover(self, a: PipelineGenome, b: PipelineGenome) -> PipelineGenome:
        da, db = asdict(a), asdict(b)
        child = {}
        # 50% crossover por bloco funcional (Prep vs Model vs Fusion), 50% uniforme gene a gene
        if self.rng.random() < 0.5:
            prep_keys = {"despike", "baseline_window", "norm_mode", "smoother"}
            fus_keys = {"knn_blend", "phys_blend", "knn_k", "margin_min"}
            p_src = da if self.rng.random() < 0.5 else db
            m_src = da if self.rng.random() < 0.5 else db
            f_src = da if self.rng.random() < 0.5 else db
            for k in da:
                child[k] = p_src[k] if k in prep_keys else (f_src[k] if k in fus_keys else m_src[k])
        else:
            for k in da:
                child[k] = da[k] if self.rng.random() < 0.5 else db[k]
        child["baseline_window"] = tuple(child["baseline_window"])
        return PipelineGenome(**child)

    def _mutate(self, g: PipelineGenome, space: dict[str, list[Any]], mut_rate: float) -> PipelineGenome:
        d = asdict(g)
        for k, vals in space.items():
            if len(vals) <= 1 or self.rng.random() >= mut_rate:
                continue
            cur = tuple(d[k]) if k == "baseline_window" else d[k]
            if cur in vals and k in {"alpha", "epsilon", "near_cut_weight", "train_t_min", "knn_blend", "phys_blend", "knn_k", "margin_min", "baseline_window"}:
                idx = vals.index(cur)
                step = -1 if self.rng.random() < 0.5 else 1
                new_idx = int(np.clip(idx + step, 0, len(vals) - 1))
                d[k] = vals[new_idx]
            else:
                d[k] = vals[int(self.rng.integers(0, len(vals)))]
        d["baseline_window"] = tuple(d["baseline_window"])
        return PipelineGenome(**d)

    def _eval_splits_fast(self, genome: PipelineGenome, splits: list[tuple[list[int], list[int]]]) -> dict[str, float]:
        p_bundle = self.prep_cache.get(genome)
        entries = p_bundle["entries"]
        spec = p_bundle["spec"]
        knn_cache = p_bundle["knn_cache"]
        phys_cache = p_bundle["phys_cache"]

        abs_errs, sym_errs, h2_errs, pen_errs, misses = [], [], [], [], []
        fold_maes = []

        for tr_idxs, ts_idxs in splits:
            tr_key = tuple(sorted(tr_idxs))
            reg_model = None

            if genome.model_family in {"huber", "ridge", "huber_onset"}:
                use_on = genome.model_family == "huber_onset"
                x_key = "X_full" if genome.feature_subset == "full" else "X_compact"
                X_tr, y_tr, w_tr = [], [], []
                for idx in tr_idxs:
                    e = entries[idx]
                    m = (e["t_rel"] >= genome.train_t_min) & (e["t_rel"] <= e["cut_rel"] + 1e-6)
                    pos = np.where(m)[0][::4]  # a cada 1.0 min
                    if len(pos) == 0:
                        continue
                    rem = np.maximum(0.0, e["cut_rel"] - e["t_rel"][pos])
                    X_part = e[x_key][pos]
                    if use_on:
                        on_list = e["on_map"][genome.onset_frac]
                        extra = np.asarray(
                            [[1.0 if on_list[p][0] else 0.0, on_list[p][1], max(0.0, e["t_rel"][p] - on_list[p][1]) if on_list[p][0] else 0.0] for p in pos],
                            dtype=float,
                        )
                        X_part = np.hstack([X_part, extra])
                        y_part = np.asarray(
                            [(e["cut_rel"] - on_list[p][1]) if on_list[p][0] else e["cut_rel"] for p in pos],
                            dtype=float,
                        )
                    elif genome.target_mode == "remaining":
                        y_part = rem
                    else:
                        y_part = np.full(len(pos), e["cut_rel"], dtype=float)
                    X_tr.append(X_part)
                    y_tr.append(y_part)
                    w_tr.append(np.where(rem <= 10.0, genome.near_cut_weight, 1.0))

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if genome.model_family == "ridge":
                        reg_model = make_pipeline(StandardScaler(), Ridge(alpha=genome.alpha))
                        reg_model.fit(np.vstack(X_tr), np.concatenate(y_tr), ridge__sample_weight=np.concatenate(w_tr))
                    else:
                        reg_model = make_pipeline(StandardScaler(), HuberRegressor(alpha=genome.alpha, epsilon=genome.epsilon, max_iter=800))
                        reg_model.fit(np.vstack(X_tr), np.concatenate(y_tr), huberregressor__sample_weight=np.concatenate(w_tr))

            fold_e = []
            for tidx in ts_idxs:
                e = entries[tidx]
                t_q, t_rel, cut_log = e["t_q"], e["t_rel"], e["cut_log"]

                # KNN cacheado por (tr_key, tidx, knn_k)
                p_knn = None
                if genome.model_family == "knn" or genome.knn_blend > 0.0:
                    k_key = (tr_key, tidx, genome.knn_k)
                    if k_key not in knn_cache:
                        knn_m = M3TrajectoryKNN(spec, k=min(genome.knn_k, len(tr_idxs)))
                        knn_m.fit([entries[j]["trial"] for j in tr_idxs])
                        sub_t, info_t = e["sub"], e["info"]
                        t_arr = sub_t["time_min"].to_numpy(dtype=float)
                        vals = []
                        for tq in t_q:
                            end_i = int(np.searchsorted(t_arr, tq, side="right"))
                            p_val, _ = knn_m._predict_rel(sub_t.iloc[:end_i], info_t)
                            vals.append(p_val)
                        knn_cache[k_key] = np.asarray(vals, dtype=float)
                    p_knn = knn_cache[k_key]

                # Físico cacheado por (tr_key, tidx)
                p_phys, a_phys = None, None
                if genome.model_family == "limiar" or genome.phys_blend > 0.0:
                    p_key = (tr_key, tidx)
                    if p_key not in phys_cache:
                        pm = M1PhysicalThreshold(spec)
                        pm.fit([entries[j]["trial"] for j in tr_idxs])
                        sub_t, info_t = e["sub"], e["info"]
                        t_arr = sub_t["time_min"].to_numpy(dtype=float)
                        pv, av = [], []
                        for tq in t_q:
                            end_i = int(np.searchsorted(t_arr, tq, side="right"))
                            p_val, a_val = pm._predict_rel(sub_t.iloc[:end_i], info_t)
                            pv.append(p_val)
                            av.append(a_val)
                        phys_cache[p_key] = (np.asarray(pv, dtype=float), np.asarray(av, dtype=bool))
                    p_phys, a_phys = phys_cache[p_key]

                hard_a = None
                if genome.model_family == "limiar":
                    if genome.knn_blend <= 0.0:
                        pred_rel = p_phys
                        hard_a = a_phys
                    else:
                        pred_rel = (1.0 - genome.knn_blend) * p_phys + genome.knn_blend * p_knn
                elif genome.model_family == "knn":
                    pred_rel = p_knn if genome.phys_blend <= 0.0 else ((1.0 - genome.phys_blend) * p_knn + genome.phys_blend * p_phys)
                else:
                    use_on = genome.model_family == "huber_onset"
                    x_key = "X_full" if genome.feature_subset == "full" else "X_compact"
                    X_ev = e[x_key]
                    if use_on:
                        on_list = e["on_map"][genome.onset_frac]
                        extra = np.asarray(
                            [[1.0 if o[0] else 0.0, o[1], max(0.0, tr_v - o[1]) if o[0] else 0.0] for o, tr_v in zip(on_list, t_rel)],
                            dtype=float,
                        )
                        X_ev = np.hstack([X_ev, extra])
                    raw = reg_model.predict(X_ev)
                    if use_on:
                        on_list = e["on_map"][genome.onset_frac]
                        pred_lin = np.asarray([(o[1] + rv) if o[0] else rv for o, rv in zip(on_list, raw)], dtype=float)
                    elif genome.target_mode == "remaining":
                        pred_lin = t_rel + np.maximum(0.0, raw)
                    else:
                        pred_lin = raw

                    w_k = genome.knn_blend if p_knn is not None else 0.0
                    w_p = genome.phys_blend if p_phys is not None else 0.0
                    w_l = max(0.20, 1.0 - w_k - w_p)
                    tot = w_l + w_k + w_p
                    pred_rel = (w_l * pred_lin) / tot
                    if w_k > 0.0:
                        pred_rel = pred_rel + (w_k * p_knn) / tot
                    if w_p > 0.0:
                        pred_rel = pred_rel + (w_p * p_phys) / tot

                pred_log = e["t_plate"] + pred_rel
                trig = hard_a if hard_a is not None else ((pred_log - genome.margin_min) <= t_q)
                ia = np.where(trig)[0]
                ip = np.where(trig & (t_q <= cut_log + 1e-6))[0]
                pre_m = t_q <= cut_log + 1e-6

                if len(ia):
                    err = float(t_q[ia[0]] - cut_log)
                else:
                    err = float(pred_log[pre_m][-1] - cut_log) if pre_m.any() else 60.0

                sym_errs.append(err)
                abs_errs.append(abs(err))
                fold_e.append(abs(err))
                pen_errs.append(float(cut_log - t_q[ip[0]]) if len(ip) else 60.0)
                misses.append(0.0 if len(ip) else 1.0)

                if pre_m.any():
                    t_p, p_p = t_q[pre_m], pred_log[pre_m]
                    i2 = int(np.argmin(np.abs(t_p - (cut_log - 2.0))))
                    h2_errs.append(abs(float(p_p[i2] - cut_log)))
                else:
                    h2_errs.append(abs(err))

            if fold_e:
                fold_maes.append(float(np.mean(fold_e)))

        abs_arr = np.asarray(abs_errs, dtype=float)
        mae = float(np.mean(abs_arr))
        h2 = float(np.mean(h2_errs))
        p90 = float(np.percentile(abs_arr, 90))
        pen = float(np.mean(pen_errs))
        fold_std = float(np.std(fold_maes)) if len(fold_maes) > 1 else 0.0

        if self.objective_mode == "seguro":
            raw_score = 0.45 * mae + 0.25 * h2 + 0.30 * min(pen, 30.0)
        else:
            raw_score = 0.50 * mae + 0.30 * h2 + 0.20 * p90

        return {
            "mae_alarm": mae,
            "bias": float(np.mean(sym_errs)),
            "mae_h2": h2,
            "p90_err": p90,
            "penalized_err": pen,
            "miss_pct": float(np.mean(misses) * 100.0),
            "fold_std": fold_std,
            "raw_score": raw_score,
        }

    def evaluate_genome(self, genome: PipelineGenome) -> dict[str, float]:
        if genome in self.eval_memo:
            return self.eval_memo[genome]

        if self.profile.validation_mode == "LODO" and self.lodo_idx:
            m = self._eval_splits_fast(genome, self.lodo_idx)
        elif self.profile.validation_mode == "LODO+LOO" and self.lodo_idx:
            m_lodo = self._eval_splits_fast(genome, self.lodo_idx)
            m_loo = self._eval_splits_fast(genome, self.loo_idx)
            m = {k: 0.6 * m_lodo[k] + 0.4 * m_loo[k] for k in m_lodo}
        else:
            m = self._eval_splits_fast(genome, self.loo_idx)

        # Fitness regularizado anti-overfitting (penaliza complexidade e instabilidade entre dobras)
        comp_pen = 0.03 * genome.complexity_score()
        instab_pen = 0.08 * m["fold_std"]
        m["fitness"] = m["raw_score"] + comp_pen + instab_pen
        self.eval_memo[genome] = m
        return m

    def run(self) -> tuple[list[tuple[PipelineGenome, dict[str, float]]], list[dict[str, Any]]]:
        t0 = time.monotonic()
        space = self._allowed_space()

        # Geração 0: sementes do Router Padrão + indivíduos aleatórios
        pop: list[PipelineGenome] = list(self._seed_genomes())
        while len(pop) < self.pop_size:
            pop.append(self._random_genome(space))

        history: list[dict[str, Any]] = []
        best_ever_fit = np.inf
        stagnant = 0

        if self.show_all:
            print(
                f"\n  [Algoritmo Genético iniciado: pop={self.pop_size}, max_gen={self.generations}, "
                f"teto={self.max_seconds/60:.1f} min, seed={self.seed}]",
                flush=True,
            )

        for gen in range(1, self.generations + 1):
            scored = [(g, self.evaluate_genome(g)) for g in pop]
            scored.sort(key=lambda x: x[1]["fitness"])

            best_g, best_m = scored[0]
            mean_fit = float(np.mean([s[1]["fitness"] for s in scored]))
            unique_cnt = len(set(pop))
            elapsed = time.monotonic() - t0

            history.append(
                {
                    "generation": gen,
                    "best_fitness": best_m["fitness"],
                    "best_raw_score": best_m["raw_score"],
                    "best_mae": best_m["mae_alarm"],
                    "best_h2": best_m["mae_h2"],
                    "mean_fitness": mean_fit,
                    "unique_pop": unique_cnt,
                    "total_evaluated": len(self.eval_memo),
                    "elapsed_sec": elapsed,
                    "best_id": best_g.short_id(),
                }
            )

            if self.progress_callback is not None:
                self.progress_callback(
                    f"GA gen {gen}/{self.generations} ({elapsed:.0f}s) · "
                    f"score={best_m['raw_score']:.2f} · MAE={best_m['mae_alarm']:.2f}m · "
                    f"{len(self.eval_memo)} genomas"
                )

            if self.show_all:
                print(
                    f"    Gen {gen:02d}/{self.generations:02d} ({elapsed:5.1f}s) | "
                    f"best_fit={best_m['fitness']:.3f} | score={best_m['raw_score']:.3f} | "
                    f"MAE={best_m['mae_alarm']:.2f}m | h2={best_m['mae_h2']:.2f}m | "
                    f"uniques={len(self.eval_memo):4d} | {best_g.short_id()}",
                    flush=True,
                )

            if best_m["fitness"] < best_ever_fit - 1e-4:
                best_ever_fit = best_m["fitness"]
                stagnant = 0
            else:
                stagnant += 1

            # Critérios de parada: teto de tempo ou estagnação por 6 gerações
            if elapsed >= self.max_seconds:
                if self.show_all:
                    print(f"    [Parada por limite de tempo ({elapsed/60:.1f} min)]", flush=True)
                break
            if stagnant >= 6 and gen >= 10:
                if self.show_all:
                    print(f"    [Convergência atingida: {stagnant} gerações sem melhora]", flush=True)
                break

            # Próxima geração: Elitismo (top 4) + Torneio + Crossover + Mutação adaptativa
            mut_rate = 0.24 if gen < self.generations * 0.6 else 0.14
            next_pop: list[PipelineGenome] = [g for g, _ in scored[:4]]
            # Injetar 2 imigrantes aleatórios por geração para manter diversidade
            next_pop.append(self._random_genome(space))
            next_pop.append(self._random_genome(space))

            def tournament() -> PipelineGenome:
                idxs = self.rng.integers(0, len(scored), size=3)
                best_i = min(idxs, key=lambda idx: scored[int(idx)][1]["fitness"])
                return scored[int(best_i)][0]

            while len(next_pop) < self.pop_size:
                p1, p2 = tournament(), tournament()
                child = self._crossover(p1, p2)
                child = self._mutate(child, space, mut_rate)
                next_pop.append(child)
            pop = next_pop

        # Retornar todos os genomas únicos ordenados por fitness regularizado
        ranked_all = sorted(self.eval_memo.items(), key=lambda x: x[1]["fitness"])
        return ranked_all, history
