"""Testes automatizados da estação Evangelion e do servidor WebSocket."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import socket
import tempfile
import unittest
import uuid

import numpy as np
import pandas as pd
from websockets.asyncio.client import connect

from evangelion.io_loader import load_recipe_folder
from evangelion.station import EvangelionStation
from evangelion.station_server import EvangelionStationServer


EVANGELION_ROOT = Path(__file__).resolve().parents[1]
RECEITAX_DIR = EVANGELION_ROOT / "input" / "ReceitaX"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_synthetic_recipe_dir(root: Path, n_trials: int = 5) -> Path:
    d = root / "ReceitaSintetica"
    d.mkdir(parents=True, exist_ok=True)
    t = np.arange(0.0, 30.0, 0.25)
    meta_rows = []
    for k in range(1, n_trials + 1):
        cut = 24.0 + 0.5 * k
        r = 6500.0 + 6000.0 / (1.0 + np.exp(-(t - (cut - 8.0)) / 3.0))
        g = 2100.0 + 180.0 * (t / 30.0)
        b = 900.0 - 65.0 * (t / 30.0)
        pd.DataFrame({"t(min)": t, "Red": r, "Green": g, "Blue": b}).to_csv(
            d / f"Ensaio{k}.csv", sep=";", index=False
        )
        meta_rows.append(
            {
                "arquivo": f"Ensaio{k}.csv",
                "corte_min": cut,
                "data": "2026-12-01" if k <= 2 else "2026-12-02",
            }
        )
    pd.DataFrame(meta_rows).to_csv(d / "metadata.csv", index=False)
    return d


class TestEvangelionStation(unittest.TestCase):
    def test_auto_import_receitax_and_read_chunks(self) -> None:
        if not RECEITAX_DIR.exists():
            self.skipTest("input/ReceitaX indisponível")
        with tempfile.TemporaryDirectory() as tmp:
            st = EvangelionStation(
                data_dir=Path(tmp) / "data",
                input_dir=EVANGELION_ROOT / "input",
                output_dir=Path(tmp) / "out",
                auto_import_input=True,
            )
            status = st.handle({"op": "status"}, now_s=0.0)
            self.assertTrue(status["ok"])
            self.assertIn("ReceitaX", status["recipes"])
            rx_lots = [lid for lid, l in status["lots"].items() if l["recipe"] == "ReceitaX"]
            self.assertEqual(len(rx_lots), 8)

            first_lot = rx_lots[0]
            lot_meta = status["lots"][first_lot]
            self.assertEqual(lot_meta["state"], "closed")
            self.assertTrue(lot_meta["annotations"])
            self.assertGreater(lot_meta["annotations"][0]["s"], 60.0)

            chunk = st.handle({"op": "read", "lot": first_lot, "from": 0}, now_s=0.0)
            self.assertTrue(chunk["ok"])
            self.assertEqual(len(chunk["rows"]), 64)
            self.assertEqual(len(chunk["rows"][0]), 4)

    def test_crud_calibration_router_genetic_release_and_production(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rec_dir = _make_synthetic_recipe_dir(tmp_path / "in", n_trials=5)
            st = EvangelionStation(
                data_dir=tmp_path / "data",
                admin_key="segredo",
                input_dir=tmp_path / "in",
                output_dir=tmp_path / "out",
                auto_import_input=True,
            )

            # Credencial inválida deve falhar
            bad = st.handle(
                {
                    "op": "recipe",
                    "request": uuid.uuid4().hex,
                    "key": "errada",
                    "recipe": "Nova",
                    "temperature": 35.0,
                    "rennet": 0.04,
                    "tol": 60.0,
                    "coverage": 1.0,
                    "within": 0.8,
                },
                now_s=0.0,
            )
            self.assertFalse(bad["ok"])

            # Idempotência de request
            req_id = uuid.uuid4().hex
            r1 = st.handle(
                {
                    "op": "configure",
                    "request": req_id,
                    "key": "segredo",
                    "period_s": 2,
                },
                now_s=0.0,
            )
            r2 = st.handle(
                {
                    "op": "configure",
                    "request": req_id,
                    "key": "segredo",
                    "period_s": 2,
                },
                now_s=0.0,
            )
            self.assertTrue(r1["ok"])
            self.assertEqual(r1, r2)
            self.assertEqual(st.period_s, 2)

            # Calibração com Router Padrão
            cal_router = st.handle(
                {
                    "op": "calibrate",
                    "request": uuid.uuid4().hex,
                    "key": "segredo",
                    "recipe": rec_dir.name,
                    "objective_mode": "precisao",
                    "use_genetic": False,
                },
                now_s=1.0,
            )
            self.assertTrue(cal_router["ok"], cal_router)
            self.assertEqual(cal_router["version"], 1)
            self.assertEqual(cal_router["winner_source"], "ROUTER_PADRAO")

            # Calibração com Algoritmo Genético (orçamento enxuto de teste)
            cal_ga = st.handle(
                {
                    "op": "calibrate",
                    "request": uuid.uuid4().hex,
                    "key": "segredo",
                    "recipe": rec_dir.name,
                    "objective_mode": "seguro",
                    "use_genetic": True,
                    "ga_pop": 8,
                    "ga_generations": 2,
                    "ga_max_minutes": 1.0,
                    "ga_seed": 7,
                },
                now_s=2.0,
            )
            self.assertTrue(cal_ga["ok"], cal_ga)
            self.assertEqual(cal_ga["version"], 2)
            self.assertIn(cal_ga["winner_source"], {"ROUTER_PADRAO", "GENETICO"})

            # Liberar versão 1 em modo exploratório (sem lote cego ainda)
            rel = st.handle(
                {
                    "op": "release",
                    "request": uuid.uuid4().hex,
                    "key": "segredo",
                    "recipe": rec_dir.name,
                    "version": 1,
                },
                now_s=3.0,
            )
            self.assertTrue(rel["ok"], rel)
            self.assertTrue(rel["exploratory"])

            # Iniciar produção e validar inferência em tempo real
            start = st.handle(
                {
                    "op": "start",
                    "request": uuid.uuid4().hex,
                    "recipe": rec_dir.name,
                    "production": True,
                    "duration": 2400,
                },
                now_s=10.0,
            )
            self.assertTrue(start["ok"], start)
            lot_id = start["running"]

            for dt in range(0, 1800, 15):
                t_now = 10.0 + dt
                r, g, b = st.generate_sample(t_now)
                st.sample(t_now, r, g, b)

            state = st.handle({"op": "status"}, now_s=1810.0)
            lot = state["lots"][lot_id]
            self.assertGreater(lot["forecast"], 0.0)
            self.assertGreater(lot["forecast_high"], lot["forecast_low"])
            self.assertIn(lot["stage"], {"AGUARDANDO", "PRE_ALERTA", "CORTE"})

            # Marcar corte e encerrar
            mk = st.handle({"op": "mark", "request": uuid.uuid4().hex, "lot": lot_id}, now_s=1815.0)
            self.assertTrue(mk["ok"])
            sp = st.handle({"op": "stop", "request": uuid.uuid4().hex, "lot": lot_id}, now_s=1816.0)
            self.assertTrue(sp["ok"])
            self.assertFalse(st.active)

    def test_websocket_server_end_to_end_and_async_calibration(self) -> None:
        async def scenario() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                rec_dir = _make_synthetic_recipe_dir(tmp_path / "in", n_trials=5)
                port = _free_port()
                st = EvangelionStation(
                    data_dir=tmp_path / "data",
                    admin_key="bancada",
                    input_dir=tmp_path / "in",
                    output_dir=tmp_path / "out",
                    auto_import_input=True,
                )
                server = EvangelionStationServer(st, host="127.0.0.1", port=port, speed=30.0)
                srv_task = asyncio.create_task(server.serve_forever())
                await asyncio.sleep(0.2)

                try:
                    url = f"ws://127.0.0.1:{port}/ws"
                    async with connect(url) as ws:
                        async def cmd(op: str, **params):
                            payload = {"op": op, "request": uuid.uuid4().hex, **params}
                            await ws.send(json.dumps(payload))
                            return json.loads(await ws.recv())

                        s0 = await cmd("status")
                        self.assertTrue(s0["ok"])
                        self.assertIn(rec_dir.name, s0["recipes"])

                        # Dispara calibração assíncrona — resposta imediata com started=True
                        cal = await cmd(
                            "calibrate",
                            key="bancada",
                            recipe=rec_dir.name,
                            objective_mode="precisao",
                            use_genetic=False,
                        )
                        self.assertTrue(cal["ok"])
                        self.assertTrue(cal.get("started"))

                        # Polls de status continuam respondendo sem bloquear até concluir
                        done = False
                        for _ in range(120):
                            st_now = await cmd("status")
                            self.assertTrue(st_now["ok"])
                            if not st_now["calibrating"] and st_now["recipes"][rec_dir.name]["versions"]:
                                done = True
                                break
                            await asyncio.sleep(0.1)
                        self.assertTrue(done, "Calibração assíncrona não concluiu no tempo esperado")

                        # Coleta rápida via WebSocket
                        started = await cmd("start", recipe=rec_dir.name, production=False, duration=600)
                        self.assertTrue(started["ok"])
                        lot = started["running"]
                        await asyncio.sleep(0.35)
                        rows = await cmd("read", lot=lot, **{"from": 0})
                        self.assertTrue(rows["ok"])
                        self.assertTrue(len(rows["rows"]) > 0)
                        if len(rows["rows"]) >= 3:
                            dts = np.diff([r[0] for r in rows["rows"]])
                            self.assertLessEqual(float(np.median(dts)), 1.5)
                        self.assertTrue((await cmd("mark", lot=lot))["ok"])
                        self.assertTrue((await cmd("stop", lot=lot))["ok"])
                finally:
                    server.stop()
                    await srv_task

        asyncio.run(scenario())

    def test_receitax_realtime_warmup_no_false_early_alarm(self) -> None:
        if not RECEITAX_DIR.exists():
            self.skipTest("input/ReceitaX indisponível")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            st = EvangelionStation(
                data_dir=tmp_path / "data",
                input_dir=EVANGELION_ROOT / "input",
                output_dir=tmp_path / "out",
                auto_import_input=True,
            )
            cal = st.handle(
                {
                    "op": "calibrate",
                    "request": uuid.uuid4().hex,
                    "key": "bancada",
                    "recipe": "ReceitaX",
                    "objective_mode": "precisao",
                    "use_genetic": False,
                },
                now_s=0.0,
            )
            self.assertTrue(cal["ok"], cal)
            rel = st.handle(
                {
                    "op": "release",
                    "request": uuid.uuid4().hex,
                    "key": "bancada",
                    "recipe": "ReceitaX",
                    "version": 1,
                },
                now_s=1.0,
            )
            self.assertTrue(rel["ok"], rel)
            started = st.handle(
                {
                    "op": "start",
                    "request": uuid.uuid4().hex,
                    "recipe": "ReceitaX",
                    "production": True,
                    "duration": 2400,
                },
                now_s=10.0,
            )
            self.assertTrue(started["ok"], started)
            lot_id = started["running"]

            stage_order = {"AGUARDANDO": 0, "PRE_ALERTA": 1, "CORTE": 2}
            max_stage = 0
            frozen_after_alarm = None
            for dt in range(0, 2100, 1):
                t_now = 10.0 + dt
                r, g, b = st.generate_sample(t_now)
                st.sample(t_now, r, g, b)
                lot = st.db["lots"][lot_id]
                cur_stage = stage_order[lot["stage"]]
                self.assertGreaterEqual(cur_stage, max_stage, f"Estágio regrediu em dt={dt}s")
                max_stage = cur_stage
                if dt < 240:
                    # Durante pré-placa / warmup não pode disparar pré-alerta nem alarme
                    self.assertLess(lot["pre_alert"], 0.0, f"Pré-alerta falso em dt={dt}s")
                    self.assertLess(lot["alarm"], 0.0, f"Alarme falso em dt={dt}s")
                if lot["forecast"] >= 0:
                    self.assertGreaterEqual(lot["forecast_high"], lot["forecast_low"])
                if lot["alarm"] >= 0:
                    snap = (lot["forecast"], lot["forecast_low"], lot["forecast_high"])
                    if frozen_after_alarm is None:
                        frozen_after_alarm = snap
                        self.assertLessEqual(lot["forecast_low"], lot["alarm"] + 1e-6)
                        self.assertLessEqual(lot["alarm"], lot["forecast_high"] + 1e-6)
                    else:
                        self.assertEqual(snap, frozen_after_alarm, "Previsão/faixa não deve derivar no pós-corte")

            final_lot = st.db["lots"][lot_id]
            self.assertGreater(final_lot["forecast"], 600.0)
            self.assertGreater(final_lot["alarm"], 900.0)
            self.assertEqual(final_lot["stage"], "CORTE")
            self.assertLessEqual(final_lot["forecast_low"], final_lot["alarm"] + 1e-6)
            self.assertLessEqual(final_lot["alarm"], final_lot["forecast_high"] + 1e-6)

    def test_single_channel_blue_only_station_and_time_s_csv_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rec_dir = tmp_path / "in" / "ReceitaAzul"
            rec_dir.mkdir(parents=True, exist_ok=True)
            t_s = np.arange(0.0, 1800.0, 15.0)
            meta_rows = []
            for k in range(1, 6):
                cut_min = 24.0 + 0.4 * k
                b = 200.0 + 90.0 / (1.0 + np.exp(-((t_s / 60.0) - (cut_min - 6.0)) / 2.5))
                # Salva diretamente no formato exportado pela estação/GUI (time_s em segundos!)
                pd.DataFrame({"time_s": t_s, "blue": b}).to_csv(rec_dir / f"L{k}.csv", index=False)
                meta_rows.append({"arquivo": f"L{k}.csv", "corte_min": cut_min})
            pd.DataFrame(meta_rows).to_csv(rec_dir / "metadata.csv", index=False)

            # 1. io_loader converte time_s -> time_min corretamente (sem erro de 60x)
            loaded_trials = load_recipe_folder(rec_dir)
            self.assertEqual(len(loaded_trials), 5)
            self.assertAlmostEqual(float(loaded_trials[0].df["time_min"].iloc[-1]), float(t_s[-1]) / 60.0, places=3)
            self.assertEqual(loaded_trials[0].channels, ("blue",))

            # 2. Estação preserva monocanal Blue sem injetar R/G falsos nem acusar falha de sensor
            st = EvangelionStation(
                data_dir=tmp_path / "data",
                input_dir=tmp_path / "in",
                output_dir=tmp_path / "out",
                auto_import_input=True,
            )
            cal = st.handle(
                {
                    "op": "calibrate",
                    "request": uuid.uuid4().hex,
                    "key": "bancada",
                    "recipe": "ReceitaAzul",
                    "objective_mode": "precisao",
                    "use_genetic": False,
                },
                now_s=0.0,
            )
            self.assertTrue(cal["ok"], cal)
            rel = st.handle(
                {
                    "op": "release",
                    "request": uuid.uuid4().hex,
                    "key": "bancada",
                    "recipe": "ReceitaAzul",
                    "version": 1,
                },
                now_s=1.0,
            )
            self.assertTrue(rel["ok"], rel)
            started = st.handle(
                {
                    "op": "start",
                    "request": uuid.uuid4().hex,
                    "recipe": "ReceitaAzul",
                    "production": True,
                    "duration": 2000,
                },
                now_s=5.0,
            )
            self.assertTrue(started["ok"], started)
            lot_id = started["running"]
            for dt in range(0, 1700, 15):
                t_now = 5.0 + dt
                r, g, b = st.generate_sample(t_now)
                self.assertEqual(r, 0.0)
                self.assertEqual(g, 0.0)
                self.assertGreater(b, 0.0)
                st.sample(t_now, r, g, b)

            lot = st.db["lots"][lot_id]
            self.assertEqual(lot["faults"], 0)
            self.assertTrue(lot["sensor_ok"])
            self.assertEqual(lot["channels"], ["blue"])
            self.assertGreater(lot["forecast"], 600.0)

            self.assertTrue(st.handle({"op": "mark", "request": uuid.uuid4().hex, "lot": lot_id}, now_s=1710.0)["ok"])
            self.assertTrue(st.handle({"op": "stop", "request": uuid.uuid4().hex, "lot": lot_id}, now_s=1711.0)["ok"])
            tr = st._lot_to_trial(lot_id, st.db["lots"][lot_id])
            self.assertIsNotNone(tr)
            assert tr is not None
            self.assertEqual(tr.channels, ("blue",))


if __name__ == "__main__":
    unittest.main()
