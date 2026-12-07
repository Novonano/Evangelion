"""Etapas 3, 4 e 5: Motor RecipeRouter (Evangelion).

Recebe 5 a 20 séries temporais de uma receita, executa:
  1. Profiling automático da receita (canal primário, baseline, dias, outliers, quantização)
  2. Seleção do menu enxuto de pares (Pré-processamento, Algoritmo) adaptado ao tamanho `n`
  3. Guarda automática de causalidade estrita (perturbação futura não altera previsão)
  4. Validação LODO / LODO+LOO / LOO sem vazamento
  5. Scorecard composto + Regra do Relógio Fixo + Navalha de Occam (empate técnico <= 0.15 min)
  6. Calibração out-of-fold do intervalo provável que encolhe + retreino final nas `n` séries
  7. Exportação do RecipeBundle (.pkl, .json, .csv, relatório .md e gráficos .png)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import pickle
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evangelion.genetic import GeneticOptimizer, GeneticPipelineModel, PipelineGenome
from evangelion.io_loader import SeriesTrial, load_recipe_folder
from evangelion.models import (
    EvangelionForecast,
    EvangelionModel,
    M0ClockBaseline,
    M1PhysicalThreshold,
    M2HuberCompact,
    M3TrajectoryKNN,
    M4ConsensusHuberPhysical,
    M5HuberFullKNN,
    M6HuberOnset,
    ShrinkingIntervalCalibrator,
)
from evangelion.preprocessing import PrepSpec, preprocess_series_causal
from evangelion.profiler import RecipeProfile, profile_recipe


STEP_MIN = 0.25
POST_CUT_WINDOW_MIN = 5.0
OCCAM_TIE_TOL_MIN = 0.15


@dataclass
class CandidateEval:
    candidate_id: str
    prep_name: str
    model_name: str
    complexity_rank: int
    is_baseline: bool
    causality_passed: bool
    mae_alarm: float
    bias: float
    mae_h2: float
    p90_err: float
    max_err: float
    within_1m_pct: float
    miss_pct: float
    penalized_err: float
    composite_score: float
    source: str = "ROUTER_PADRAO"


@dataclass
class RecipeBundle:
    recipe_name: str
    objective_mode: str              # "precisao" | "seguro"
    profile: RecipeProfile
    winner_id: str
    winner_source: str               # "ROUTER_PADRAO" | "GENETICO"
    winner_prep: PrepSpec
    winner_model_name: str
    beat_fixed_clock: bool
    occam_applied: bool
    model: EvangelionModel           # treinado nas `n` séries + calibrador de intervalo pronto!
    ranking: list[CandidateEval]
    validation_per_trial: list[dict]
    alerts: list[str]
    router_best_id: str = ""
    router_best_score: float = 0.0
    genetic_summary: dict[str, Any] | None = None

    def predict_realtime(self, prefix_df: pd.DataFrame) -> EvangelionForecast:
        """Inferência causal em tempo real para uma nova batelada da receita."""
        return self.model.predict_prefix(prefix_df)

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        pkl_path = out / "recipe_bundle.pkl"
        with open(pkl_path, "wb") as fh:
            pickle.dump(self, fh)

        summary: dict[str, Any] = {
            "recipe_name": self.recipe_name,
            "objective_mode": self.objective_mode,
            "winner_id": self.winner_id,
            "winner_source": self.winner_source,
            "router_best_id": self.router_best_id,
            "router_best_score": self.router_best_score,
            "winner_prep": asdict(self.winner_prep),
            "winner_model_name": self.winner_model_name,
            "beat_fixed_clock": self.beat_fixed_clock,
            "occam_applied": self.occam_applied,
            "profile": asdict(self.profile),
            "alerts": self.alerts,
            "ranking": [asdict(c) for c in self.ranking],
        }
        if self.genetic_summary is not None:
            summary["genetic"] = {
                k: v for k, v in self.genetic_summary.items() if k not in {"history", "top_genomes_rows"}
            }
            (out / "best_genome.json").write_text(
                json.dumps(self.genetic_summary["best_genome"], indent=2, ensure_ascii=False)
            )
            pd.DataFrame(self.genetic_summary["history"]).to_csv(out / "genetic_history.csv", index=False)
            pd.DataFrame(self.genetic_summary["top_genomes_rows"]).to_csv(out / "top_genomes.csv", index=False)
            _plot_genetic_evolution(self, out / "evolucao_genetica.png")

        (out / "diagnostic_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        pd.DataFrame([asdict(c) for c in self.ranking]).to_csv(out / "candidates_ranking.csv", index=False)
        pd.DataFrame(
            [{k: v for k, v in r.items() if k not in {"forecasts", "sub_full"}} for r in self.validation_per_trial]
        ).to_csv(out / "winner_validation_per_trial.csv", index=False)

        _write_markdown_report(self, out / "RELATORIO_EVANGELION.md")
        _plot_ranking(self, out / "ranking_candidatos.png")
        _plot_winner_series(self, out / "series_previsao_vs_anotado.png")
        return pkl_path

    @staticmethod
    def load(pkl_path: str | Path) -> "RecipeBundle":
        with open(pkl_path, "rb") as fh:
            return pickle.load(fh)


def _simulate_trial(model: EvangelionModel, trial: SeriesTrial) -> tuple[dict, list[tuple[float, float]]]:
    """Simulação estritamente causal a cada 15 s; retorna métricas + pares (rem_hat, abs_err) out-of-fold."""
    df = trial.df
    cut = float(trial.cut_min)
    t_end = float(df["time_min"].iloc[-1])
    t_sim_max = min(t_end, cut + POST_CUT_WINDOW_MIN)

    sub_full, info_full = preprocess_series_causal(df, model.prep_spec)
    t_plate = float(info_full["t_plate"])
    t_start = max(float(df["time_min"].iloc[0]) + 4.0, t_plate + 2.0)
    t_arr = sub_full["time_min"].to_numpy(dtype=float)

    forecasts: list[EvangelionForecast] = []
    oof_pairs: list[tuple[float, float]] = []
    alarm_any: float | None = None
    alarm_pre: float | None = None
    pre_alert_min: float | None = None

    for step_i, t_q in enumerate(np.arange(t_start, t_sim_max + 1e-9, STEP_MIN)):
        end_i = int(np.searchsorted(t_arr, t_q, side="right"))
        if end_i < 4:
            continue
        fc = model.predict_preprocessed(sub_full.iloc[:end_i], info_full)
        forecasts.append(fc)
        if t_q <= cut + 1e-6 and step_i % 4 == 0:
            oof_pairs.append((max(0.0, fc.point_min - t_q), abs(cut - fc.point_min)))
        if pre_alert_min is None and fc.pre_alert_triggered:
            pre_alert_min = float(t_q)
        if alarm_any is None and fc.alarm_triggered:
            alarm_any = float(t_q)
        if alarm_pre is None and fc.alarm_triggered and t_q <= cut + 1e-6:
            alarm_pre = float(t_q)

    pre_cut = [f for f in forecasts if f.t_now <= cut + 1e-6]
    if alarm_any is not None:
        sym_err = alarm_any - cut
    else:
        sym_err = (pre_cut[-1].point_min - cut) if pre_cut else 60.0

    pen_err = (cut - alarm_pre) if alarm_pre is not None else 60.0
    if pre_cut:
        near_h2 = min(pre_cut, key=lambda f: abs(f.t_now - (cut - 2.0)))
        mae_h2 = abs(near_h2.point_min - cut)
    else:
        mae_h2 = abs(sym_err)

    row = {
        "trial_id": trial.trial_id,
        "day_id": trial.day_id,
        "t_plate": t_plate,
        "cut_min": cut,
        "cut_rel": cut - t_plate,
        "pred_min": cut + sym_err,
        "pred_rel": (cut + sym_err) - t_plate,
        "pre_alert_min": pre_alert_min,
        "sym_err_min": sym_err,
        "abs_err_min": abs(sym_err),
        "mae_h2": mae_h2,
        "penalized_err_min": pen_err,
        "missed_before_cut": alarm_pre is None,
        "forecasts": forecasts,
        "sub_full": sub_full,
    }
    return row, oof_pairs


def _check_causality_guard(factory: Callable[[], EvangelionModel], trials: list[SeriesTrial]) -> bool:
    """Guarda automática de causalidade: perturbar dados futuros não pode alterar a previsão em t_q."""
    if len(trials) < 3:
        return True
    model = factory()
    model.fit(trials[:-1])
    tr = trials[-1]
    t_arr = tr.df["time_min"].to_numpy(dtype=float)
    t_q = float(t_arr[len(t_arr) // 2])
    pref_a = tr.df.loc[tr.df["time_min"] <= t_q].copy()

    df_mut = tr.df.copy()
    for ch in ("red", "green", "blue"):
        if ch in df_mut.columns:
            df_mut.loc[df_mut["time_min"] > t_q, ch] = 999999.0
    pref_b = df_mut.loc[df_mut["time_min"] <= t_q].copy()

    fa = model.predict_prefix(pref_a)
    fb = model.predict_prefix(pref_b)
    return abs(fa.point_min - fb.point_min) < 1e-9 and fa.alarm_triggered == fb.alarm_triggered


class RecipeRouter:
    """Router automático de pré-processamento + algoritmo para receitas de 5 a 20 séries."""

    def __init__(self, objective_mode: str = "precisao"):
        if objective_mode not in {"precisao", "seguro"}:
            raise ValueError("objective_mode deve ser 'precisao' ou 'seguro'")
        self.objective_mode = objective_mode

    def _build_candidates(self, profile: RecipeProfile) -> list[tuple[str, PrepSpec, Callable[[], EvangelionModel]]]:
        ch = profile.primary_channel
        bw = profile.best_baseline_window
        n = profile.n_trials

        p1 = PrepSpec("P1_Ratio_SMA", primary_channel=ch, baseline_window=bw, norm_mode="ratio", smoother="sma_0.8")
        p2 = PrepSpec("P2_Log_SMA", primary_channel=ch, baseline_window=bw, norm_mode="log_ratio", smoother="sma_0.8")
        p3 = PrepSpec("P3_Ratio_LocalLin", primary_channel=ch, baseline_window=bw, norm_mode="ratio", smoother="local_linear_1.0")

        cands: list[tuple[str, PrepSpec, Callable[[], EvangelionModel]]] = [
            ("M0_Relogio_Fixo__P1", p1, lambda s=p1: M0ClockBaseline(s)),
            ("M1_Limiar_Fisico__P3_LocalLin", p3, lambda s=p3: M1PhysicalThreshold(s)),
            ("M2_Huber_Compact__P1_Ratio", p1, lambda s=p1: M2HuberCompact(s)),
            ("M3_KNN_Trajetoria__P1_Ratio", p1, lambda s=p1: M3TrajectoryKNN(s, k=min(4, max(2, n - 2)))),
            ("M4_Consenso_Huber_Limiar__P3", p3, lambda s=p3: M4ConsensusHuberPhysical(s)),
        ]
        # Log Beer-Lambert faz sentido especialmente quando há ganho relevante (> 15%) ou RGB
        if profile.primary_gain_at_cut >= 0.15 or len(profile.available_channels) >= 2:
            cands.append(("M2_Huber_Compact__P2_Log", p2, lambda s=p2: M2HuberCompact(s)))

        # Modelos mais expressivos liberados apenas quando n >= 8/9 (trava anti-overfitting)
        if n >= 8:
            cands.append(("M5_Huber_Full_KNN__P1_Ratio", p1, lambda s=p1: M5HuberFullKNN(s)))
        if profile.use_onset_candidates:
            cands.append(("M6_Huber_Onset__P1_Ratio", p1, lambda s=p1: M6HuberOnset(s)))

        return cands

    def _build_splits(self, trials: list[SeriesTrial], profile: RecipeProfile) -> tuple[list, list]:
        loo_splits = [([t for j, t in enumerate(trials) if j != i], [trials[i]]) for i in range(len(trials))]
        lodo_splits = []
        if profile.n_days >= 2:
            for d in profile.days_list:
                tr_d = [t for t in trials if t.day_id != d]
                ts_d = [t for t in trials if t.day_id == d]
                if len(tr_d) >= 3 and len(ts_d) >= 1:
                    lodo_splits.append((tr_d, ts_d))
        return loo_splits, lodo_splits

    def _evaluate_splits(self, splits: list, factory: Callable[[], EvangelionModel]) -> tuple[dict, list[dict], list[tuple[float, float]]]:
        per_trial, all_oof = [], []
        for trs, tsts in splits:
            model = factory()
            model.fit(trs)
            for tr in tsts:
                row, oof = _simulate_trial(model, tr)
                per_trial.append(row)
                all_oof.extend(oof)
        abs_errs = np.array([r["abs_err_min"] for r in per_trial], dtype=float)
        metrics = {
            "mae_alarm": float(np.mean(abs_errs)),
            "bias": float(np.mean([r["sym_err_min"] for r in per_trial])),
            "mae_h2": float(np.mean([r["mae_h2"] for r in per_trial])),
            "p90_err": float(np.percentile(abs_errs, 90)),
            "max_err": float(np.max(abs_errs)),
            "within_1m_pct": float(np.mean(abs_errs <= 1.0) * 100.0),
            "miss_pct": float(np.mean([r["missed_before_cut"] for r in per_trial]) * 100.0),
            "penalized_err": float(np.mean([r["penalized_err_min"] for r in per_trial])),
        }
        return metrics, per_trial, all_oof

    def _eval_candidate(
        self,
        cid: str,
        prep_spec: PrepSpec,
        factory: Callable[[], EvangelionModel],
        trials: list[SeriesTrial],
        profile: RecipeProfile,
        loo_splits: list,
        lodo_splits: list,
        source: str,
        show_all: bool,
    ) -> tuple[CandidateEval | None, dict | None]:
        ok_causal = _check_causality_guard(factory, trials)
        probe = factory()
        if not ok_causal:
            if show_all:
                print(f"    [REJEITADO - CAUSALIDADE] {cid}", flush=True)
            return None, None

        if profile.validation_mode == "LODO" and lodo_splits:
            m, pts, oof = self._evaluate_splits(lodo_splits, factory)
        elif profile.validation_mode == "LODO+LOO" and lodo_splits:
            m_lodo, _, oof_lodo = self._evaluate_splits(lodo_splits, factory)
            m_loo, pts_loo, oof_loo = self._evaluate_splits(loo_splits, factory)
            m = {k: 0.6 * m_lodo[k] + 0.4 * m_loo[k] for k in m_lodo}
            pts = pts_loo
            oof = oof_lodo + oof_loo
        else:
            m, pts, oof = self._evaluate_splits(loo_splits, factory)

        if self.objective_mode == "seguro":
            score = 0.45 * m["mae_alarm"] + 0.25 * m["mae_h2"] + 0.30 * min(m["penalized_err"], 30.0)
        else:
            score = 0.50 * m["mae_alarm"] + 0.30 * m["mae_h2"] + 0.20 * m["p90_err"]

        ev = CandidateEval(
            candidate_id=cid,
            prep_name=prep_spec.name,
            model_name=probe.name,
            complexity_rank=probe.complexity_rank,
            is_baseline=probe.is_baseline,
            causality_passed=ok_causal,
            mae_alarm=m["mae_alarm"],
            bias=m["bias"],
            mae_h2=m["mae_h2"],
            p90_err=m["p90_err"],
            max_err=m["max_err"],
            within_1m_pct=m["within_1m_pct"],
            miss_pct=m["miss_pct"],
            penalized_err=m["penalized_err"],
            composite_score=score,
            source=source,
        )
        return ev, {"prep": prep_spec, "factory": factory, "pts": pts, "oof": oof}

    def route(
        self,
        trials: list[SeriesTrial],
        recipe_name: str = "Receita",
        show_all: bool = False,
        use_genetic: bool = False,
        ga_pop: int = 48,
        ga_generations: int = 25,
        ga_max_minutes: float = 10.0,
        ga_seed: int = 42,
    ) -> RecipeBundle:
        profile = profile_recipe(trials)
        candidates = self._build_candidates(profile)
        loo_splits, lodo_splits = self._build_splits(trials, profile)

        if show_all:
            print(f"\n  [Avaliando {len(candidates)} combinações do Router Padrão — validação: {profile.validation_mode}]", flush=True)
            for idx_c, (cid, ps, fac) in enumerate(candidates, start=1):
                probe = fac()
                print(
                    f"    ({idx_c:02d}/{len(candidates):02d}) {cid:32s} | "
                    f"Prep: ch={ps.primary_channel}, base={ps.baseline_window}, norm={ps.norm_mode}, smooth={ps.smoother} | "
                    f"Algo: {probe.name} (complexidade={probe.complexity_rank})",
                    flush=True,
                )

        evals: list[CandidateEval] = []
        details: dict[str, dict] = {}

        for cid, prep_spec, factory in candidates:
            ev, det = self._eval_candidate(
                cid, prep_spec, factory, trials, profile, loo_splits, lodo_splits, source="ROUTER_PADRAO", show_all=show_all
            )
            if ev is not None and det is not None:
                evals.append(ev)
                details[cid] = det

        evals.sort(key=lambda e: e.composite_score)

        # Vencedor do Router Padrão (com Navalha de Occam)
        clock_ev = next((e for e in evals if e.is_baseline), None)
        router_sensory = [e for e in evals if not e.is_baseline]
        best_router_raw = router_sensory[0]
        router_ties = [e for e in router_sensory if (e.composite_score - best_router_raw.composite_score) <= OCCAM_TIE_TOL_MIN]
        router_winner = min(router_ties, key=lambda e: (e.complexity_rank, e.composite_score))
        router_occam = router_winner.candidate_id != best_router_raw.candidate_id

        winner_ev = router_winner
        winner_source = "ROUTER_PADRAO"
        occam_applied = router_occam
        genetic_summary: dict[str, Any] | None = None
        alerts = list(profile.warnings)

        # Modo Genético: evolui e compara os Top 5 finalistas exatamente nas MESMAS normas do Router!
        if use_genetic:
            ga = GeneticOptimizer(
                trials=trials,
                profile=profile,
                loo_splits=loo_splits,
                lodo_splits=lodo_splits,
                objective_mode=self.objective_mode,
                pop_size=ga_pop,
                generations=ga_generations,
                max_minutes=ga_max_minutes,
                seed=ga_seed,
                show_all=show_all,
            )
            ranked_genomes, ga_history = ga.run()

            # Reavaliar Top 5 genomas distintos como modelos standalone na MESMA função de validação do Router
            if show_all:
                print("\n  [Validando Top 5 genomas standalone sob as MESMAS normas do Router Padrão...]", flush=True)

            ga_evals: list[CandidateEval] = []
            seen_ids: set[str] = set()
            for rank_i, (genome, _) in enumerate(ranked_genomes[:15]):
                gid = genome.short_id()
                if gid in seen_ids or gid in details:
                    continue
                seen_ids.add(gid)
                prep_g = genome.to_prep_spec(profile.primary_channel)
                fac_g = lambda g=genome, ch=profile.primary_channel: GeneticPipelineModel(g, ch)
                ev_g, det_g = self._eval_candidate(
                    gid, prep_g, fac_g, trials, profile, loo_splits, lodo_splits, source="GENETICO", show_all=show_all
                )
                if ev_g is not None and det_g is not None:
                    ga_evals.append(ev_g)
                    evals.append(ev_g)
                    details[gid] = det_g
                if len(ga_evals) >= 5:
                    break

            evals.sort(key=lambda e: e.composite_score)

            top_rows = [
                {
                    "rank": i + 1,
                    "genome_id": g.short_id(),
                    "fitness": m["fitness"],
                    "raw_score": m["raw_score"],
                    "mae_alarm": m["mae_alarm"],
                    "mae_h2": m["mae_h2"],
                    "p90_err": m["p90_err"],
                    "miss_pct": m["miss_pct"],
                    "complexity": g.complexity_score(),
                    **{k: str(v) if isinstance(v, tuple) else v for k, v in asdict(g).items()},
                }
                for i, (g, m) in enumerate(ranked_genomes[:25])
            ]

            best_ga_ev = min(ga_evals, key=lambda e: e.composite_score) if ga_evals else None
            best_ga_genome = ranked_genomes[0][0]
            if best_ga_ev is not None:
                # Encontrar o genoma exato correspondente ao melhor ga_ev validado
                for g, _ in ranked_genomes[:25]:
                    if g.short_id() == best_ga_ev.candidate_id:
                        best_ga_genome = g
                        break

                # Comparação justa nas MESMAS normas (incluindo Navalha de Occam = 0.15 min!):
                # Genético só substitui Router Padrão se:
                #   (a) vencer por mais de OCCAM_TIE_TOL_MIN (0.15 min), OU
                #   (b) vencer em score E tiver complexidade <= Router Padrão.
                score_gain = router_winner.composite_score - best_ga_ev.composite_score
                ga_wins = (score_gain > OCCAM_TIE_TOL_MIN) or (
                    score_gain > 1e-4 and best_ga_ev.complexity_rank <= router_winner.complexity_rank
                )
                if ga_wins:
                    winner_ev = best_ga_ev
                    winner_source = "GENETICO"
                    occam_applied = False
                    alerts.append(
                        f"GENÉTICO VENCEU o Router Padrão nas mesmas normas: {best_ga_ev.candidate_id} "
                        f"(score={best_ga_ev.composite_score:.2f}, MAE={best_ga_ev.mae_alarm:.2f}m) vs "
                        f"{router_winner.candidate_id} (score={router_winner.composite_score:.2f}, MAE={router_winner.mae_alarm:.2f}m)."
                    )
                else:
                    winner_ev = router_winner
                    winner_source = "ROUTER_PADRAO"
                    alerts.append(
                        f"ROUTER PADRÃO MANTIDO: melhor genético ({best_ga_ev.candidate_id}, score={best_ga_ev.composite_score:.2f}, "
                        f"complexidade={best_ga_ev.complexity_rank}) não superou {router_winner.candidate_id} "
                        f"(score={router_winner.composite_score:.2f}, complexidade={router_winner.complexity_rank}) sob a regra de desempate (<= {OCCAM_TIE_TOL_MIN:.2f}m)."
                    )

            genetic_summary = {
                "pop_size": ga.pop_size,
                "generations_run": len(ga_history),
                "total_unique_evaluated": len(ranked_genomes),
                "elapsed_sec": ga_history[-1]["elapsed_sec"] if ga_history else 0.0,
                "seed": ga_seed,
                "best_ga_id": best_ga_ev.candidate_id if best_ga_ev else best_ga_genome.short_id(),
                "best_ga_score": best_ga_ev.composite_score if best_ga_ev else float(ranked_genomes[0][1]["raw_score"]),
                "best_ga_mae": best_ga_ev.mae_alarm if best_ga_ev else float(ranked_genomes[0][1]["mae_alarm"]),
                "best_genome": {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(best_ga_genome).items()},
                "history": ga_history,
                "top_genomes_rows": top_rows,
            }

        beat_clock = True if clock_ev is None else (winner_ev.composite_score <= clock_ev.composite_score + 0.05)

        if not beat_clock and clock_ev is not None:
            alerts.append(
                f"ALERTA: Melhor modelo sensorial ({winner_ev.candidate_id}, score={winner_ev.composite_score:.2f}) "
                f"não superou o Relógio Fixo (score={clock_ev.composite_score:.2f}). Verificar sinal do sensor ou variabilidade da anotação."
            )
        if occam_applied and winner_source == "ROUTER_PADRAO":
            alerts.append(
                f"Navalha de Occam aplicada: {winner_ev.candidate_id} empatou tecnicamente (<= {OCCAM_TIE_TOL_MIN:.2f}m) "
                f"com {best_router_raw.candidate_id} e foi escolhido por ser mais simples."
            )

        # Retreinar o vencedor único em TODAS as `n` séries e calibrar o intervalo provável com os resíduos out-of-fold
        win_info = details[winner_ev.candidate_id]
        final_model = win_info["factory"]()
        final_model.fit(trials)
        oof_pairs = win_info["oof"]
        if oof_pairs:
            rem_arr = np.array([x[0] for x in oof_pairs], dtype=float)
            err_arr = np.array([x[1] for x in oof_pairs], dtype=float)
            final_model.calibrator.fit(rem_arr, err_arr)

        return RecipeBundle(
            recipe_name=recipe_name,
            objective_mode=self.objective_mode,
            profile=profile,
            winner_id=winner_ev.candidate_id,
            winner_source=winner_source,
            winner_prep=win_info["prep"],
            winner_model_name=winner_ev.model_name,
            beat_fixed_clock=beat_clock,
            occam_applied=occam_applied,
            model=final_model,
            ranking=evals,
            validation_per_trial=win_info["pts"],
            alerts=alerts,
            router_best_id=router_winner.candidate_id,
            router_best_score=router_winner.composite_score,
            genetic_summary=genetic_summary,
        )

    def route_folder(
        self,
        input_folder: str | Path,
        output_folder: str | Path | None = None,
        show_all: bool = False,
        use_genetic: bool = False,
        ga_pop: int = 48,
        ga_generations: int = 25,
        ga_max_minutes: float = 10.0,
        ga_seed: int = 42,
    ) -> RecipeBundle:
        in_path = Path(input_folder)
        trials = load_recipe_folder(in_path)
        bundle = self.route(
            trials,
            recipe_name=in_path.name,
            show_all=show_all,
            use_genetic=use_genetic,
            ga_pop=ga_pop,
            ga_generations=ga_generations,
            ga_max_minutes=ga_max_minutes,
            ga_seed=ga_seed,
        )
        if output_folder is not None:
            bundle.save(output_folder)
        return bundle


def _write_markdown_report(bundle: RecipeBundle, path: Path) -> None:
    p = bundle.profile
    lines = [
        f"# Relatório Evangelion — Receita `{bundle.recipe_name}`",
        "",
        "## 1. Decisão Final do Router",
        f"- **Vencedor escolhido**: **`{bundle.winner_id}`**",
        f"- **Origem do vencedor**: **`{bundle.winner_source}`** *(Router Padrão: `{bundle.router_best_id}`, score=`{bundle.router_best_score:.2f}`)*",
        f"- **Pré-processamento**: `{bundle.winner_prep.name}` (canal primário: `{bundle.winner_prep.primary_channel}`, baseline: `{bundle.winner_prep.baseline_window}`, norm: `{bundle.winner_prep.norm_mode}`, filtro: `{bundle.winner_prep.smoother}`)",
        f"- **Modo de objetivo**: `{bundle.objective_mode}` | **Protocolo de validação**: `{p.validation_mode}`",
        f"- **Superou Relógio Fixo?**: `{'SIM' if bundle.beat_fixed_clock else 'NÃO (atenção!)'}` | **Navalha de Occam aplicada?**: `{'SIM' if bundle.occam_applied else 'NÃO'}`",
        "",
        "## 2. Diagnóstico Automático da Receita",
        f"- **Séries válidas**: `{p.n_trials}` | **Dias/Lotes**: `{p.n_days}` ({', '.join(p.days_list) if p.days_list else 'não informado'})",
        f"- **Canais disponíveis**: `{', '.join(p.available_channels)}` → **Primário escolhido**: `{p.primary_channel}` (ganho médio: `{p.primary_gain_at_cut*100:.1f}%`, CV no corte: `{p.primary_cv_at_cut_pct:.2f}%`)",
        f"- **Cortes anotados (`t_rel`)**: média `{p.cut_mean_rel:.2f} ± {p.cut_std_rel:.2f} min` (min `{p.cut_min_rel:.2f}`, max `{p.cut_max_rel:.2f}`)",
        f"- **CV da fase lag (`onset`)**: `{p.onset_cv_pct:.1f}%` (candidatos `t_onset` ativados: `{p.use_onset_candidates}`)",
        "",
    ]
    if bundle.alerts:
        lines.append("### Alertas de Qualidade e Decisão")
        for a in bundle.alerts:
            lines.append(f"- {a}")
        lines.append("")

    lines.append("## 3. Ranking de Candidatos (Estritamente Causal)")
    lines.append("")
    lines.append("| Pos | Origem | Candidato | Score | MAE Alarme (min) | Viés | MAE `-2m` | P90 Erro | `<=1m` | Miss | Penalizado |")
    lines.append("| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for idx, c in enumerate(bundle.ranking, start=1):
        mark = " **★**" if c.candidate_id == bundle.winner_id else ""
        lines.append(
            f"| {idx} | `{c.source}` | `{c.candidate_id}`{mark} | **{c.composite_score:.2f}** | {c.mae_alarm:.2f} | {c.bias:+.2f} | "
            f"{c.mae_h2:.2f} | {c.p90_err:.2f} | {c.within_1m_pct:.0f}% | {c.miss_pct:.0f}% | {c.penalized_err:.2f} |"
        )
    if bundle.genetic_summary is not None:
        gs = bundle.genetic_summary
        lines.extend(
            [
                "",
                "## 4. Resumo da Busca Genética",
                f"- **População**: `{gs['pop_size']}` | **Gerações rodadas**: `{gs['generations_run']}` | **Genomas únicos avaliados**: `{gs['total_unique_evaluated']}` | **Tempo**: `{gs['elapsed_sec']:.1f} s`",
                f"- **Melhor Genético validado**: `{gs['best_ga_id']}` (score=`{gs['best_ga_score']:.2f}`, MAE=`{gs['best_ga_mae']:.2f}m`)",
                f"- **Melhor Router Padrão**: `{bundle.router_best_id}` (score=`{bundle.router_best_score:.2f}`)",
                f"- **Decisão final nas mesmas normas**: **`{bundle.winner_source}`** (`{bundle.winner_id}`)",
                "- Arquivos extras: `best_genome.json`, `genetic_history.csv`, `top_genomes.csv`, `evolucao_genetica.png`",
            ]
        )
    lines.append("")
    lines.append("## 5. Artefatos Salvos")
    lines.append("- `recipe_bundle.pkl` — modelo treinado + pré-processamento + calibrador de intervalo pronto para inferência em tempo real")
    lines.append("- `diagnostic_summary.json` — diagnóstico e métricas em JSON")
    lines.append("- `ranking_candidatos.png` e `series_previsao_vs_anotado.png` — gráficos comparativos")
    path.write_text("\n".join(lines))


def _plot_ranking(bundle: RecipeBundle, path: Path) -> None:
    df = pd.DataFrame([asdict(c) for c in bundle.ranking]).sort_values("composite_score")
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(11, max(4.2, 0.55 * len(df) + 1.5)))
    colors = [
        "#16a34a" if cid == bundle.winner_id else ("#dc2626" if is_b else "#2563eb")
        for cid, is_b in zip(df["candidate_id"], df["is_baseline"])
    ]
    ax.barh(y - 0.17, df["composite_score"], height=0.33, color=colors, alpha=0.9, label="Score Composto")
    ax.barh(y + 0.17, df["mae_alarm"], height=0.33, color="#93c5fd", alpha=0.85, label="MAE Alarme (min)")
    ax.set_yticks(y)
    ax.set_yticklabels(df["candidate_id"], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Erro / Score (min) — menor é melhor")
    ax.set_title(
        f"Evangelion Router — `{bundle.recipe_name}` ({bundle.profile.validation_mode}) | Vencedor: {bundle.winner_id}",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8.5)
    for i, (_, r) in enumerate(df.iterrows()):
        ax.text(max(r["composite_score"], r["mae_alarm"]) + 0.05, i, f"score={r['composite_score']:.2f} | MAE={r['mae_alarm']:.2f}m", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_genetic_evolution(bundle: RecipeBundle, path: Path) -> None:
    if bundle.genetic_summary is None or not bundle.genetic_summary.get("history"):
        return
    hist = pd.DataFrame(bundle.genetic_summary["history"])
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Painel A: Convergência por geração
    axes[0].plot(hist["generation"], hist["best_fitness"], marker="o", color="#7c3aed", linewidth=2.0, label="Melhor Fitness (regularizado)")
    axes[0].plot(hist["generation"], hist["best_raw_score"], marker="s", color="#2563eb", linewidth=1.7, label="Melhor Score (mesmas normas)")
    axes[0].plot(hist["generation"], hist["best_mae"], marker="^", color="#16a34a", linewidth=1.6, label="Melhor MAE Alarme (min)")
    axes[0].axhline(
        bundle.router_best_score,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Router Padrão ({bundle.router_best_score:.2f})",
    )
    axes[0].set_title(
        f"Convergência do Algoritmo Genético ({bundle.genetic_summary['total_unique_evaluated']} genomas únicos)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Geração")
    axes[0].set_ylabel("Score / Erro (min)")
    axes[0].grid(True, alpha=0.28)
    axes[0].legend(fontsize=8)

    # Painel B: Top 10 candidatos unificados (Router Padrão vs Genético nas mesmas normas)
    top_df = pd.DataFrame([asdict(c) for c in bundle.ranking[:10]]).sort_values("composite_score")
    y = np.arange(len(top_df))
    cols = [
        "#16a34a" if cid == bundle.winner_id else ("#7c3aed" if src == "GENETICO" else "#2563eb")
        for cid, src in zip(top_df["candidate_id"], top_df["source"])
    ]
    axes[1].barh(y, top_df["composite_score"], color=cols, alpha=0.9)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([f"[{s[:3]}] {c}" for s, c in zip(top_df["source"], top_df["candidate_id"])], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Score Composto (mesmas normas)")
    axes[1].set_title(f"Router Padrão vs Genético | Vencedor: {bundle.winner_source}", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, axis="x", alpha=0.3)
    for i, (_, r) in enumerate(top_df.iterrows()):
        axes[1].text(r["composite_score"] + 0.02, i, f"{r['composite_score']:.2f} (MAE {r['mae_alarm']:.2f}m)", va="center", fontsize=7.8)

    fig.suptitle(f"Evangelion Genético — `{bundle.recipe_name}` | Origem Vencedor: {bundle.winner_source}", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_winner_series(bundle: RecipeBundle, path: Path) -> None:
    pts = bundle.validation_per_trial[:12]  # mostra até 12 painéis
    n = len(pts)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.6 * rows), squeeze=False)
    for idx, r in enumerate(pts):
        ax = axes[idx // cols][idx % cols]
        sub = r["sub_full"]
        t = sub["t_rel"].to_numpy(dtype=float)
        p = sub["P_norm"].to_numpy(dtype=float)
        cut_rel = r["cut_rel"]
        pred_rel = r["pred_rel"]
        ax.plot(t, p, color="#b91c1c", linewidth=1.8, label=f"{bundle.winner_prep.primary_channel.capitalize()} norm")
        yc = float(np.interp(cut_rel, t, p))
        yp = float(np.interp(pred_rel, t, p))
        ax.axvline(cut_rel, color="#111827", linestyle="--", linewidth=1.4, label=f"Anot ({cut_rel:.1f}m)")
        ax.scatter([cut_rel], [yc], s=95, color="#111827", marker="*", zorder=6)
        ax.axvline(pred_rel, color="#16a34a", linestyle="-.", linewidth=1.4, label=f"Prev ({pred_rel:.1f}m)")
        ax.scatter([pred_rel], [yp], s=55, color="#16a34a", marker="D", edgecolor="white", zorder=7)
        ax.set_title(f"{r['trial_id']} | err={r['sym_err_min']:+.2f}m", fontsize=9, fontweight="bold")
        ax.set_xlabel("t_rel (min)", fontsize=8)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7, loc="upper left")
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    mae = float(np.mean([r["abs_err_min"] for r in bundle.validation_per_trial]))
    fig.suptitle(
        f"Evangelion — `{bundle.recipe_name}` | Vencedor: {bundle.winner_id} (MAE = {mae:.2f} min)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_genetic_evolution(bundle: RecipeBundle, path: Path) -> None:
    if bundle.genetic_summary is None or not bundle.genetic_summary.get("history"):
        return
    hist = pd.DataFrame(bundle.genetic_summary["history"])
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Painel A: Convergência por geração
    axes[0].plot(hist["generation"], hist["best_fitness"], marker="o", color="#7c3aed", linewidth=2.0, label="Melhor Fitness (regularizado)")
    axes[0].plot(hist["generation"], hist["best_raw_score"], marker="s", color="#2563eb", linewidth=1.7, label="Melhor Score (mesmas normas)")
    axes[0].plot(hist["generation"], hist["best_mae"], marker="^", color="#16a34a", linewidth=1.6, label="Melhor MAE Alarme (min)")
    axes[0].axhline(
        bundle.router_best_score,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Router Padrão ({bundle.router_best_score:.2f})",
    )
    axes[0].set_title(
        f"Convergência do Algoritmo Genético ({bundle.genetic_summary['total_unique_evaluated']} genomas únicos)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].set_xlabel("Geração")
    axes[0].set_ylabel("Score / Erro (min)")
    axes[0].grid(True, alpha=0.28)
    axes[0].legend(fontsize=8)

    # Painel B: Top 10 candidatos unificados (Router Padrão vs Genético nas mesmas normas)
    top_df = pd.DataFrame([asdict(c) for c in bundle.ranking[:10]]).sort_values("composite_score")
    y = np.arange(len(top_df))
    cols = [
        "#16a34a" if cid == bundle.winner_id else ("#7c3aed" if src == "GENETICO" else "#2563eb")
        for cid, src in zip(top_df["candidate_id"], top_df["source"])
    ]
    axes[1].barh(y, top_df["composite_score"], color=cols, alpha=0.9)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([f"[{s[:3]}] {c}" for s, c in zip(top_df["source"], top_df["candidate_id"])], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Score Composto (mesmas normas)")
    axes[1].set_title(f"Router Padrão vs Genético | Vencedor: {bundle.winner_source}", fontsize=10.5, fontweight="bold")
    axes[1].grid(True, axis="x", alpha=0.3)
    for i, (_, r) in enumerate(top_df.iterrows()):
        axes[1].text(r["composite_score"] + 0.02, i, f"{r['composite_score']:.2f} (MAE {r['mae_alarm']:.2f}m)", va="center", fontsize=7.8)

    fig.suptitle(f"Evangelion Genético — `{bundle.recipe_name}` | Origem Vencedor: {bundle.winner_source}", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
