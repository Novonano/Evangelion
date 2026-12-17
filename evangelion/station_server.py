"""Servidor WebSocket assíncrono da estação local Evangelion.

Expõe o mesmo protocolo JSON de `ws://127.0.0.1:8080/ws` esperado pela GUI Qt6/FluentQt,
com suporte a:
  - Simulação em tempo real (com aceleração `--speed` de 1x a 120x);
  - Calibração assíncrona do RecipeRouter e do Algoritmo Genético (--genetic) em thread de fundo,
    sem travar `status` nem `read`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import time
from typing import Any

from websockets.asyncio.server import ServerConnection, serve

from evangelion.station import EvangelionStation


class EvangelionStationServer:
    """Servidor WebSocket asyncio em torno de `EvangelionStation`."""

    def __init__(
        self,
        station: EvangelionStation,
        host: str = "127.0.0.1",
        port: int = 8080,
        speed: float = 1.0,
    ):
        self.station = station
        self.host = host
        self.port = port
        self.speed = max(1.0, min(120.0, float(speed)))
        self._t0 = time.monotonic()
        self._last_sample_s = -1e9
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._stop_event = asyncio.Event()

    def now_s(self) -> float:
        return (time.monotonic() - self._t0) * self.speed

    async def _run_calibration_bg(self, job: dict[str, Any]) -> None:
        try:
            await asyncio.to_thread(self.station.execute_calibration_job, job)
        except Exception:
            # Erro já gravado em `station._calibration_error` para o próximo `status`
            pass

    async def _handle_connection(self, ws: ServerConnection) -> None:
        async for raw in ws:
            if not isinstance(raw, str):
                continue
            try:
                q = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(q, dict) or not isinstance(q.get("op"), str):
                continue

            op = q["op"]
            if op == "calibrate":
                try:
                    job = self.station.begin_calibration_job(q)
                    task = asyncio.create_task(self._run_calibration_bg(job))
                    self._bg_tasks.add(task)
                    task.add_done_callback(self._bg_tasks.discard)
                    result: dict[str, Any] = {
                        "ok": True,
                        "started": True,
                        "calibrating": True,
                        "running": "",
                        "op": op,
                    }
                except Exception as exc:
                    result = {"ok": False, "error": str(exc), "op": op}
            else:
                before = self.station.active
                result = self.station.handle(q, self.now_s())
                if not before and self.station.active:
                    self._last_sample_s = -1e9
                result["op"] = op

            await ws.send(json.dumps(result, ensure_ascii=False))

    async def _sampler_loop(self) -> None:
        while not self._stop_event.is_set():
            now = self.now_s()
            if self.station.active:
                period = float(self.station.period_s)
                if self._last_sample_s < 0:
                    self._last_sample_s = now - period
                steps = 0
                while self.station.active and (now - self._last_sample_s) >= period and steps < 64:
                    next_t = self._last_sample_s + period
                    r, g, b = self.station.generate_sample(next_t)
                    self.station.sample(next_t, r, g, b)
                    self._last_sample_s = next_t
                    steps += 1
                self.station.tick(now)
            sleep_s = max(0.05, min(0.5, 1.0 / self.speed))
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_s)
            except asyncio.TimeoutError:
                pass

    async def serve_forever(self) -> None:
        sampler = asyncio.create_task(self._sampler_loop())
        try:
            async with serve(self._handle_connection, self.host, self.port):
                print(
                    f"[Evangelion Station] WebSocket ativo em ws://{self.host}:{self.port}/ws "
                    f"(dados: {self.station.dir}, speed={self.speed:g}x)",
                    flush=True,
                )
                await self._stop_event.wait()
        finally:
            self._stop_event.set()
            sampler.cancel()
            try:
                await sampler
            except asyncio.CancelledError:
                pass
            if self._bg_tasks:
                await asyncio.gather(*self._bg_tasks, return_exceptions=True)

    def stop(self) -> None:
        self._stop_event.set()


def main(argv: list[str] | None = None) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Servidor WebSocket da estação local Evangelion.")
    parser.add_argument("--host", default="127.0.0.1", help="Endereço de escuta (padrão: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Porta WebSocket (padrão: 8080)")
    parser.add_argument(
        "--data-dir",
        default=str(repo_root / "station_data"),
        help="Diretório de persistência do estado e lotes da estação",
    )
    parser.add_argument(
        "--input-dir",
        default=str(repo_root / "input"),
        help="Diretório de receitas Evangelion a sincronizar automaticamente",
    )
    parser.add_argument(
        "--output-dir",
        default=str(repo_root / "output"),
        help="Diretório de saída dos RecipeBundles e relatórios",
    )
    parser.add_argument("--key", default="bancada", help="Credencial administrativa da estação")
    parser.add_argument("--speed", type=float, default=1.0, help="Aceleração do relógio local (1 a 120)")
    args = parser.parse_args(argv)

    station = EvangelionStation(
        data_dir=args.data_dir,
        admin_key=args.key,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        auto_import_input=True,
    )
    server = EvangelionStationServer(station, host=args.host, port=args.port, speed=args.speed)
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
