"""Testes de integridade dos dados, causalidade estrita e encolhimento de intervalos."""

from __future__ import annotations

import unittest
import numpy as np

from src.algorithms import (
    FixedClockPredictor,
    HybridThresholdML,
    KineticInflectionPredictor,
    MultiChannelCausalML,
    OpticalThresholdKinematic,
    PesquisaNov18BlueRidge,
)
from src.dec2_deep_study import (
    AdaptiveR0RedThreshold,
    EnrichedMLPredictor,
    EnsembleDec2Causal,
    MultiChannelIndexThreshold,
    OnlineSigmoidPredictor,
    PureRedThreshold,
    TrajectoryKNNPredictor,
)
from src.optimize_best_model import OptimizedHuberDec2Predictor
from src.data_loader import load_all_campaigns
from src.preprocessing import causal_despike, preprocess_prefix_causal
from src.preprocessing_lab import PrepConfig, preprocess_with_config
from src.high_roi_experiments import UnifiedCoagulationPredictor, detect_onset_causal
from src.cross_date_clustering import extract_scale_invariant_causal_features, get_primary_series_causal
from src.cluster_models_benchmark import detect_onset_primary_causal, extract_cluster_routing_vector


class TestDataAndCausality(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.camps = load_all_campaigns()

    def test_campaign_counts_and_monotonicity(self) -> None:
        expected = {"Sep9": 15, "Sep23": 6, "Oct30": 8, "Nov18": 9, "Dec2": 8}
        for name, count in expected.items():
            trials = self.camps[name]
            self.assertEqual(len(trials), count, f"{name}: contagem inesperada")
            for tr in trials:
                t = tr.df["time_min"].to_numpy(dtype=float)
                self.assertTrue(np.all(np.diff(t) > 0), f"{tr.full_id}: tempo não estritamente crescente")
                self.assertTrue(np.isfinite(tr.cut_min) and tr.cut_min > 0, f"{tr.full_id}: corte inválido")

    def test_causal_despike_has_zero_future_leakage(self) -> None:
        tr = self.camps["Nov18"][4]  # Rodada_5 (contém spikes extremos)
        red = tr.df["red"].to_numpy(dtype=float)
        k = len(red) // 2

        clean_orig = causal_despike(red)
        mutated = red.copy()
        mutated[k + 1 :] = 999999.0
        clean_mut = causal_despike(mutated)

        np.testing.assert_allclose(clean_orig[: k + 1], clean_mut[: k + 1], rtol=0.0, atol=1e-12)

    def test_preprocess_prefix_strictly_causal(self) -> None:
        tr = self.camps["Dec2"][2]  # log18
        t_q = 16.0
        pref_a = tr.df.loc[tr.df["time_min"] <= t_q].copy()

        df_mut = tr.df.copy()
        df_mut.loc[df_mut["time_min"] > t_q, ["red", "green", "blue"]] = 500000.0
        pref_b = df_mut.loc[df_mut["time_min"] <= t_q].copy()

        sub_a, info_a = preprocess_prefix_causal(pref_a, has_rgb=True)
        sub_b, info_b = preprocess_prefix_causal(pref_b, has_rgb=True)
        np.testing.assert_allclose(sub_a["R_norm"].to_numpy(), sub_b["R_norm"].to_numpy(), rtol=0.0, atol=1e-12)
        self.assertEqual(info_a["t_plate"], info_b["t_plate"])

    def test_preprocessing_lab_variants_strictly_causal(self) -> None:
        tr = self.camps["Dec2"][2]  # log18
        t_q = 16.0
        pref_a = tr.df.loc[tr.df["time_min"] <= t_q].copy()
        df_mut = tr.df.copy()
        df_mut.loc[df_mut["time_min"] > t_q, ["red", "green", "blue"]] = 500000.0
        pref_b = df_mut.loc[df_mut["time_min"] <= t_q].copy()

        configs = [
            PrepConfig("base_05_15", "hampel", "0.5_1.5", "ratio", "sma_0.8"),
            PrepConfig("log_sma", "hampel", "0.5_1.5", "log_ratio", "sma_0.8"),
            PrepConfig("local_lin", "hampel", "0.5_1.5", "ratio", "local_linear_1.0"),
            PrepConfig("dark_rmed", "hampel", "0.5_1.5", "dark_subtract", "rmed_0.8"),
            PrepConfig("chrom_ema", "median9", "1.0_3.0", "chromatic", "ema_0.25"),
        ]
        for cfg in configs:
            sa, ia = preprocess_with_config(pref_a, cfg)
            sb, ib = preprocess_with_config(pref_b, cfg)
            np.testing.assert_allclose(
                sa["R_norm"].to_numpy(), sb["R_norm"].to_numpy(), rtol=0.0, atol=1e-12, err_msg=cfg.name
            )
            self.assertEqual(ia["R0"], ib["R0"], cfg.name)

    def test_unified_and_onset_strictly_causal(self) -> None:
        train = self.camps["Dec2"][:6]
        test_tr = self.camps["Dec2"][6]
        t_q = 18.0
        pref_a = test_tr.df.loc[test_tr.df["time_min"] <= t_q].copy()
        df_mut = test_tr.df.copy()
        df_mut.loc[df_mut["time_min"] > t_q, ["red", "green", "blue"]] = 500000.0
        pref_b = df_mut.loc[df_mut["time_min"] <= t_q].copy()

        # 1. detect_onset_causal sem vazamento
        cfg = PrepConfig("base", "hampel", "0.5_1.5", "ratio", "sma_0.8")
        sa, _ = preprocess_with_config(pref_a, cfg)
        sb, _ = preprocess_with_config(pref_b, cfg)
        self.assertEqual(detect_onset_causal(sa, 1.08), detect_onset_causal(sb, 1.08))

        # 2. UnifiedCoagulationPredictor (com e sem onset, 2 estágios)
        for use_onset in (False, True):
            m = UnifiedCoagulationPredictor(use_onset=use_onset, onset_thresh=1.08)
            m.fit(train, calibrate_intervals=True)
            fa = m.predict_prefix_two_stage(pref_a)
            fb = m.predict_prefix_two_stage(pref_b)
            self.assertAlmostEqual(fa.point_min, fb.point_min, places=10)
            self.assertAlmostEqual(fa.low_min, fb.low_min, places=10)
            self.assertAlmostEqual(fa.high_min, fb.high_min, places=10)
            self.assertEqual(fa.stage, fb.stage)
            self.assertLessEqual(m.calibrator.half_width(2.0), m.calibrator.half_width(15.0) + 1e-12)

    def test_cross_date_scale_invariant_features_causal(self) -> None:
        tr = self.camps["Dec2"][2]
        t_rel, p_sm, _, _, _ = get_primary_series_causal(tr)
        f_orig = extract_scale_invariant_causal_features(t_rel, p_sm, 12.0)
        p_mut = p_sm.copy()
        p_mut[t_rel > 12.0] = 9999.0
        f_mut = extract_scale_invariant_causal_features(t_rel, p_mut, 12.0)
        np.testing.assert_allclose(f_orig, f_mut, rtol=0.0, atol=1e-12)
        # Vetor de roteamento de cluster (com e sem amplitude) e onset primário também causais
        for inc_amp in (False, True):
            r_orig = extract_cluster_routing_vector(t_rel, p_sm, 12.0, include_amplitude=inc_amp)
            r_mut = extract_cluster_routing_vector(t_rel, p_mut, 12.0, include_amplitude=inc_amp)
            np.testing.assert_allclose(r_orig, r_mut, rtol=0.0, atol=1e-12)
        self.assertEqual(
            detect_onset_primary_causal(t_rel, p_sm, 12.0),
            detect_onset_primary_causal(t_rel, p_mut, 12.0),
        )

    def test_all_models_causal_and_interval_shrinks(self) -> None:
        train = self.camps["Dec2"][:6]
        test_tr = self.camps["Dec2"][6]

        models = [
            FixedClockPredictor(channel_mode="rgb"),
            PesquisaNov18BlueRidge(),
            OpticalThresholdKinematic(channel_mode="rgb"),
            KineticInflectionPredictor(channel_mode="rgb"),
            MultiChannelCausalML(estimator="ridge", channel_mode="rgb"),
            MultiChannelCausalML(estimator="huber", channel_mode="rgb"),
            HybridThresholdML(channel_mode="rgb"),
            PureRedThreshold(),
            AdaptiveR0RedThreshold(),
            MultiChannelIndexThreshold(),
            OnlineSigmoidPredictor(),
            EnrichedMLPredictor(kind="huber"),
            TrajectoryKNNPredictor(),
            EnsembleDec2Causal(alarm_margin_min=0.8),
            OptimizedHuberDec2Predictor(
                feat_set="compact_r_b_10", target="direct_cut", reg="huber",
                alpha=40.0, epsilon=1.35, smooth_win=0.8, w_knn=0.0, margin=0.70,
            ),
            OptimizedHuberDec2Predictor(
                feat_set="all_24", target="direct_cut", reg="huber",
                alpha=8.0, epsilon=1.2, smooth_win=0.8, w_knn=0.15, margin=0.70,
            ),
        ]

        for model in models:
            model.fit(train, calibrate_intervals=True)
            # 1. Encolhimento monotônico do calibrador conforme tempo restante diminui
            w_far = model.calibrator.half_width(15.0)
            w_near = model.calibrator.half_width(2.0)
            self.assertLessEqual(w_near, w_far + 1e-12, f"{model.name}: intervalo não encolheu")

            # 2. Causalidade estrita e ordem [low_min <= point_min <= high_min]
            t_q = 18.0
            pref_a = test_tr.df.loc[test_tr.df["time_min"] <= t_q].copy()
            fc_a = model.predict_prefix(pref_a, has_rgb=True)

            df_mut = test_tr.df.copy()
            df_mut.loc[df_mut["time_min"] > t_q, ["red", "green", "blue"]] = 123456.0
            pref_b = df_mut.loc[df_mut["time_min"] <= t_q].copy()
            fc_b = model.predict_prefix(pref_b, has_rgb=True)

            self.assertAlmostEqual(fc_a.point_min, fc_b.point_min, places=10, msg=f"{model.name}: vazamento futuro")
            self.assertAlmostEqual(fc_a.low_min, fc_b.low_min, places=10)
            self.assertAlmostEqual(fc_a.high_min, fc_b.high_min, places=10)
            self.assertLessEqual(fc_a.low_min, fc_a.point_min + 1e-9)
            self.assertLessEqual(fc_a.point_min, fc_a.high_min + 1e-9)


if __name__ == "__main__":
    unittest.main()
