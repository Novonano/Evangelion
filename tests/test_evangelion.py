"""Testes unitários do pacote Evangelion: I/O, causalidade estrita, roteamento e serialização."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from evangelion.io_loader import load_recipe_folder
from evangelion.models import (
    M0ClockBaseline,
    M1PhysicalThreshold,
    M2HuberCompact,
    M3TrajectoryKNN,
    M4ConsensusHuberPhysical,
    M5HuberFullKNN,
    M6HuberOnset,
)
from evangelion.preprocessing import PrepSpec, preprocess_series_causal
from evangelion.router import RecipeBundle, RecipeRouter


EVANGELION_ROOT = Path(__file__).resolve().parents[1]
DADOS_ROOT = (EVANGELION_ROOT / "Dados") if (EVANGELION_ROOT / "Dados").exists() else (EVANGELION_ROOT.parent / "Dados")


class TestEvangelion(unittest.TestCase):
    def test_generic_csv_and_metadata_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ReceitaTeste"
            d.mkdir()
            t = np.arange(0.0, 30.0, 0.2)
            for k in range(1, 6):
                r = 6500.0 + 6000.0 / (1.0 + np.exp(-(t - (17.0 + 0.3 * k)) / 3.0))
                g = 2100.0 + 200.0 * (t / 30.0)
                b = 900.0 - 70.0 * (t / 30.0)
                df = pd.DataFrame({"t(min)": t, "Red": r, "Green": g, "Blue": b})
                df.to_csv(d / f"Ensaio{k}.csv", sep=";", index=False)

            meta = pd.DataFrame(
                {
                    "arquivo": [f"Ensaio{k}.csv" for k in range(1, 6)],
                    "corte_min": [26.0, 26.5, 27.0, 27.5, 28.0],
                    "data": ["2026-12-01", "2026-12-01", "2026-12-02", "2026-12-02", "2026-12-02"],
                }
            )
            meta.to_csv(d / "metadata.csv", index=False)

            trials = load_recipe_folder(d)
            self.assertEqual(len(trials), 5)
            self.assertEqual(trials[0].cut_source, "annotated")
            self.assertEqual(trials[0].day_id, "2026-12-01")

            # Testar roteamento + persistência + inferência em tempo real
            out_dir = Path(tmp) / "out"
            router = RecipeRouter(objective_mode="precisao")
            bundle = router.route_folder(d, out_dir)
            pkl = out_dir / "recipe_bundle.pkl"
            self.assertTrue(pkl.exists())
            self.assertTrue((out_dir / "RELATORIO_EVANGELION.md").exists())
            self.assertTrue((out_dir / "ranking_candidatos.png").exists())

            loaded = RecipeBundle.load(pkl)
            pref = trials[0].df.loc[trials[0].df["time_min"] <= 18.0]
            fc = loaded.predict_realtime(pref)
            self.assertTrue(np.isfinite(fc.point_min))
            self.assertLessEqual(fc.low_min, fc.point_min + 1e-9)
            self.assertLessEqual(fc.point_min, fc.high_min + 1e-9)
            self.assertLessEqual(loaded.model.calibrator.half_width(2.0), loaded.model.calibrator.half_width(15.0) + 1e-12)

    def test_strict_causality_all_preps_and_models_on_dec2(self) -> None:
        if not (DADOS_ROOT / "Dec2").exists():
            self.skipTest("Pasta ../Dados/Dec2 indisponível")
        trials = load_recipe_folder(DADOS_ROOT / "Dec2")
        self.assertEqual(len(trials), 8)

        train = trials[:7]
        test_tr = trials[7]
        t_q = 18.0
        pref_a = test_tr.df.loc[test_tr.df["time_min"] <= t_q].copy()
        df_mut = test_tr.df.copy()
        df_mut.loc[df_mut["time_min"] > t_q, ["red", "green", "blue"]] = 999999.0
        pref_b = df_mut.loc[df_mut["time_min"] <= t_q].copy()

        specs = [
            PrepSpec("P1_Ratio_SMA", "red", (0.5, 1.5), "ratio", "sma_0.8"),
            PrepSpec("P2_Log_SMA", "red", (0.5, 1.5), "log_ratio", "sma_0.8"),
            PrepSpec("P3_Ratio_LocalLin", "red", (0.5, 1.5), "ratio", "local_linear_1.0"),
        ]
        for sp in specs:
            sa, ia = preprocess_series_causal(pref_a, sp)
            sb, ib = preprocess_series_causal(pref_b, sp)
            np.testing.assert_allclose(sa["P_norm"].to_numpy(), sb["P_norm"].to_numpy(), rtol=0.0, atol=1e-12)
            self.assertEqual(ia["P0"], ib["P0"])

        p1 = specs[0]
        for m in [
            M0ClockBaseline(p1),
            M1PhysicalThreshold(specs[2]),
            M2HuberCompact(p1),
            M3TrajectoryKNN(p1),
            M4ConsensusHuberPhysical(specs[2]),
            M5HuberFullKNN(p1),
            M6HuberOnset(p1),
        ]:
            m.fit(train)
            fa = m.predict_prefix(pref_a)
            fb = m.predict_prefix(pref_b)
            self.assertAlmostEqual(fa.point_min, fb.point_min, places=10, msg=m.name)
            self.assertEqual(fa.stage, fb.stage, msg=m.name)

    def test_genetic_mode_causality_reproducibility_and_bundle(self) -> None:
        if not (DADOS_ROOT / "Dec2").exists():
            self.skipTest("Pasta ../Dados/Dec2 indisponível")
        trials = load_recipe_folder(DADOS_ROOT / "Dec2")
        router = RecipeRouter(objective_mode="precisao")

        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "run1"
            out2 = Path(tmp) / "run2"
            b1 = router.route(trials, recipe_name="Dec2", use_genetic=True, ga_pop=10, ga_generations=3, ga_seed=123)
            b2 = router.route(trials, recipe_name="Dec2", use_genetic=True, ga_pop=10, ga_generations=3, ga_seed=123)
            b1.save(out1)
            b2.save(out2)

            self.assertIn(b1.winner_source, {"ROUTER_PADRAO", "GENETICO"})
            self.assertEqual(b1.winner_id, b2.winner_id)
            self.assertEqual(b1.winner_source, b2.winner_source)
            self.assertTrue((out1 / "best_genome.json").exists())
            self.assertTrue((out1 / "genetic_history.csv").exists())
            self.assertTrue((out1 / "top_genomes.csv").exists())
            self.assertTrue((out1 / "evolucao_genetica.png").exists())

            # Causalidade estrita do modelo vencedor carregado do disco
            loaded = RecipeBundle.load(out1 / "recipe_bundle.pkl")
            tr = trials[0]
            t_q = 18.0
            pref_a = tr.df.loc[tr.df["time_min"] <= t_q].copy()
            df_mut = tr.df.copy()
            df_mut.loc[df_mut["time_min"] > t_q, ["red", "green", "blue"]] = 999999.0
            pref_b = df_mut.loc[df_mut["time_min"] <= t_q].copy()
            fa = loaded.predict_realtime(pref_a)
            fb = loaded.predict_realtime(pref_b)
            self.assertAlmostEqual(fa.point_min, fb.point_min, places=10)
            self.assertEqual(fa.stage, fb.stage)


if __name__ == "__main__":
    unittest.main()
