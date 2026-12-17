"""Núcleo da estação local Evangelion compatível com o protocolo WebSocket da GUI Qt6.

Mantém estado persistente de receitas, lotes, anotações e versões calibradas,
integrando-se diretamente a `io_loader`, `RecipeRouter`, `GeneticOptimizer` e
`RecipeBundle.predict_realtime`.

Convenção de unidades:
  - Protocolo WebSocket / armazenamento de séries da estação: segundos (`time_s`).
  - Motor interno Evangelion (`SeriesTrial`, `RecipeRouter`, `EvangelionForecast`): minutos (`time_min`).
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from evangelion.io_loader import SeriesTrial, load_recipe_folder
from evangelion.preprocessing import detect_plate_insertion_causal
from evangelion.router import RecipeBundle, RecipeRouter, _simulate_trial


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return cleaned or "receita"


def _has_series_files(folder: Path) -> bool:
    return any(p.is_file() and p.suffix.lower() in {".txt", ".csv", ".xlsx"} for p in folder.iterdir())


class EvangelionStation:
    """Estação local persistente movida pelo motor Evangelion."""

    def __init__(
        self,
        data_dir: str | Path,
        admin_key: str = "bancada",
        input_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        auto_import_input: bool = True,
    ):
        self.dir = Path(data_dir)
        self.lots_dir = self.dir / "lots"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lots_dir.mkdir(parents=True, exist_ok=True)

        self.admin_key = admin_key
        self.input_dir = Path(input_dir) if input_dir is not None else None
        self.output_dir = Path(output_dir) if output_dir is not None else (self.dir / "output")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self.device_name = "evangelion-local"
        self.storage_failed = False

        self.db: dict[str, Any] = {
            "revision": 0,
            "period_s": 1,
            "recipes": {},
            "lots": {},
            "requests": {},
            "imported_folders": [],
        }
        self._running: str = ""
        self._origin_s: float = 0.0
        self._active_rows: list[list[float]] = []
        self._active_bundle: RecipeBundle | None = None
        self._active_red_baseline: float | None = None
        self._last_infer_s: float = -1e9
        self._lot_cache: dict[str, list[list[float]]] = {}

        # Estado de simulação local para geração de amostras RGB em tempo real
        self._sim_curve: np.ndarray | None = None  # colunas: [t_s, r, g, b]
        self._sim_channels: tuple[str, ...] = ("red", "green", "blue")
        self._sim_scale: float = 1.0
        self._sim_rng = np.random.default_rng()
        self._sim_index: dict[str, int] = {}

        # Estado de calibração assíncrona
        self._calibrating: bool = False
        self._calibration_recipe: str = ""
        self._calibration_progress: str = ""
        self._calibration_error: str = ""

        self._load_state()
        if auto_import_input and self.input_dir is not None and self.input_dir.exists():
            self.sync_input_directory(self.input_dir)

    # ------------------------------------------------------------------
    # Persistência e leitura de séries
    # ------------------------------------------------------------------
    def _state_path(self) -> Path:
        return self.dir / "state.json"

    def _lot_csv_path(self, lot_id: str) -> Path:
        return self.lots_dir / f"{_safe_name(lot_id)}.csv"

    def _load_state(self) -> None:
        state_file = self._state_path()
        if state_file.exists():
            data = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "recipes" in data and "lots" in data:
                self.db.update(data)
                self.db.setdefault("imported_folders", [])
                self.db.setdefault("requests", {})
                self.db.setdefault("period_s", 1)

        # Recuperar lotes que ficaram abertos em um encerramento abrupto
        changed = False
        for lot_id, lot in self.db["lots"].items():
            if lot.get("state") == "open":
                rows = self._load_lot_rows(lot_id)
                lot["count"] = len(rows)
                lot["end"] = float(rows[-1][0]) if rows else 0.0
                lot["state"] = "interrupted"
                changed = True
        if changed:
            self._persist()

    def _persist(self) -> None:
        try:
            self.db["revision"] = int(self.db.get("revision", 0)) + 1
            tmp = self.dir / "state.json.tmp"
            tmp.write_text(json.dumps(self.db, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._state_path())
        except OSError as exc:
            self.storage_failed = True
            self._running = ""
            raise RuntimeError(f"Falha ao gravar estado: {exc}") from exc

    def _write_lot_rows(self, lot_id: str, rows: list[list[float]]) -> None:
        path = self._lot_csv_path(lot_id)
        tmp = path.with_suffix(".csv.tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["time_s", "red", "green", "blue"])
            for r in rows:
                w.writerow([f"{r[0]:.3f}", f"{r[1]:.4f}", f"{r[2]:.4f}", f"{r[3]:.4f}"])
        os.replace(tmp, path)
        self._lot_cache[lot_id] = rows

    def _append_lot_row(self, lot_id: str, row: list[float]) -> None:
        path = self._lot_csv_path(lot_id)
        write_header = not path.exists()
        with open(path, "a", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            if write_header:
                w.writerow(["time_s", "red", "green", "blue"])
            w.writerow([f"{row[0]:.3f}", f"{row[1]:.4f}", f"{row[2]:.4f}", f"{row[3]:.4f}"])

    def _load_lot_rows(self, lot_id: str) -> list[list[float]]:
        if lot_id == self._running and self._active_rows:
            return self._active_rows
        if lot_id in self._lot_cache:
            return self._lot_cache[lot_id]
        path = self._lot_csv_path(lot_id)
        if not path.exists():
            return []
        rows: list[list[float]] = []
        with open(path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                return []
            for parts in reader:
                if len(parts) < 4:
                    continue
                rows.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])
        self._lot_cache[lot_id] = rows
        return rows

    def free_bytes(self) -> int:
        try:
            return int(shutil.disk_usage(self.dir).free)
        except OSError:
            return 0

    # ------------------------------------------------------------------
    # Propriedades de estado
    # ------------------------------------------------------------------
    @property
    def period_s(self) -> int:
        return int(self.db.get("period_s", 1))

    @property
    def active(self) -> bool:
        return bool(self._running)

    @property
    def calibrating(self) -> bool:
        return self._calibrating

    # ------------------------------------------------------------------
    # Importação de pastas Evangelion (`input/`)
    # ------------------------------------------------------------------
    def sync_input_directory(self, input_dir: str | Path) -> list[str]:
        root = Path(input_dir)
        if not root.exists() or not root.is_dir():
            return []
        imported: list[str] = []
        targets: list[Path] = []
        if _has_series_files(root):
            targets = [root]
        else:
            targets = sorted([p for p in root.iterdir() if p.is_dir() and _has_series_files(p)])
        for folder in targets:
            norm_key = str(folder.resolve())
            if norm_key in self.db.get("imported_folders", []) and folder.name in self.db["recipes"]:
                continue
            try:
                self.import_recipe_folder(folder, recipe_name=folder.name)
                imported.append(folder.name)
            except Exception:
                # Ignora subpastas que ainda não possuem séries suficientes
                continue
        return imported

    def import_recipe_folder(
        self,
        folder: str | Path,
        recipe_name: str | None = None,
    ) -> dict[str, Any]:
        folder_path = Path(folder)
        trials = load_recipe_folder(folder_path)
        name = (recipe_name or folder_path.name).strip()
        if not name:
            raise ValueError("Nome de receita inválido.")

        with self._lock:
            if self._running:
                raise RuntimeError("Finalize o lote em andamento antes de importar uma pasta.")
            if self._calibrating:
                raise RuntimeError("Aguarde o término da calibração em andamento.")

            temps = [tr.temperature_c for tr in trials if tr.temperature_c is not None]
            avg_temp = float(np.mean(temps)) if temps else 35.0
            recipes = self.db["recipes"]
            if name not in recipes:
                recipes[name] = {
                    "id": name,
                    "temperature": round(avg_temp, 2),
                    "rennet": 0.04,
                    "tol": 60.0,
                    "coverage": 1.0,
                    "within": 0.8,
                    "archived": False,
                    "active": 0,
                    "versions": [],
                }
            else:
                recipes[name]["archived"] = False

            recipe_obj = recipes[name]
            added_lots: list[str] = []
            for tr in trials:
                lot_id = f"{_safe_name(name)}_{_safe_name(tr.trial_id)}"
                if lot_id in self.db["lots"]:
                    continue
                df = tr.df
                t_s = (df["time_min"].to_numpy(dtype=float) * 60.0).tolist()
                r_arr = df["red"].to_numpy(dtype=float).tolist() if "red" in df.columns else [0.0] * len(t_s)
                g_arr = df["green"].to_numpy(dtype=float).tolist() if "green" in df.columns else [0.0] * len(t_s)
                b_arr = df["blue"].to_numpy(dtype=float).tolist() if "blue" in df.columns else [0.0] * len(t_s)
                rows = [[t_s[i], r_arr[i], g_arr[i], b_arr[i]] for i in range(len(t_s))]
                self._write_lot_rows(lot_id, rows)

                dt_s = float(np.median(np.diff(t_s))) if len(t_s) > 2 else float(self.period_s)
                end_s = float(t_s[-1]) if t_s else 0.0
                cut_s = float(tr.cut_min * 60.0)
                self.db["lots"][lot_id] = {
                    "recipe": name,
                    "temperature": float(tr.temperature_c) if tr.temperature_c is not None else recipe_obj["temperature"],
                    "rennet": recipe_obj["rennet"],
                    "period_s": max(1, int(round(dt_s))),
                    "version": 0,
                    "state": "closed",
                    "duration": end_s,
                    "count": len(rows),
                    "end": end_s,
                    "alarm": -1.0,
                    "pre_alert": -1.0,
                    "forecast": -1.0,
                    "forecast_low": -1.0,
                    "forecast_high": -1.0,
                    "stage": "AGUARDANDO",
                    "sensor_ok": True,
                    "faults": 0,
                    "synthetic": False,
                    "imported": True,
                    "channels": list(tr.channels),
                    "day_id": tr.day_id,
                    "annotations": [{"s": cut_s, "source": tr.cut_source}],
                }
                added_lots.append(lot_id)

            norm_key = str(folder_path.resolve())
            if norm_key not in self.db["imported_folders"]:
                self.db["imported_folders"].append(norm_key)
            self._persist()
            return {"recipe": name, "imported_lots": len(added_lots), "total_trials": len(trials)}

    # ------------------------------------------------------------------
    # Conversão de lotes da estação -> SeriesTrial do Evangelion
    # ------------------------------------------------------------------
    def _lot_to_trial(self, lot_id: str, lot: dict[str, Any]) -> SeriesTrial | None:
        rows = self._load_lot_rows(lot_id)
        if len(rows) < 10:
            return None
        annotations = lot.get("annotations") or []
        if not annotations:
            return None
        arr = np.asarray(rows, dtype=float)
        data: dict[str, Any] = {"time_min": arr[:, 0] / 60.0}
        stored_channels = lot.get("channels")
        avail: list[str] = []
        for idx, ch in ((1, "red"), (2, "green"), (3, "blue")):
            if stored_channels:
                if ch in stored_channels:
                    data[ch] = arr[:, idx]
                    avail.append(ch)
            elif np.any(arr[:, idx] > 0):
                data[ch] = arr[:, idx]
                avail.append(ch)
        if not avail:
            return None
        df = pd.DataFrame(data)
        df = df.sort_values("time_min").groupby("time_min", as_index=False).mean().reset_index(drop=True)
        last_ann = annotations[-1]
        cut_min = float(last_ann["s"]) / 60.0
        return SeriesTrial(
            trial_id=lot_id,
            df=df,
            cut_min=cut_min,
            cut_source=str(last_ann.get("source", "annotated")),
            channels=tuple(avail),
            day_id=lot.get("day_id"),
            temperature_c=float(lot["temperature"]) if lot.get("temperature") is not None else None,
        )

    def _eligible_training_trials(self, recipe_id: str) -> tuple[list[SeriesTrial], dict[str, int]]:
        trials: list[SeriesTrial] = []
        revisions: dict[str, int] = {}
        for lot_id, lot in self.db["lots"].items():
            if lot.get("recipe") != recipe_id:
                continue
            if lot.get("state") != "closed":
                continue
            if int(lot.get("faults", 0)) != 0:
                continue
            annotations = lot.get("annotations") or []
            if not annotations:
                continue
            tr = self._lot_to_trial(lot_id, lot)
            if tr is not None:
                trials.append(tr)
                revisions[lot_id] = len(annotations)
        return trials, revisions

    # ------------------------------------------------------------------
    # Simulação local de amostras RGB (para bancada sem placa física)
    # ------------------------------------------------------------------
    def _prepare_simulation_curve(self, recipe_id: str) -> None:
        candidate_lots = [
            lot_id
            for lot_id, lot in self.db["lots"].items()
            if lot.get("recipe") == recipe_id and lot.get("state") == "closed" and int(lot.get("count", 0)) >= 20
        ]
        if candidate_lots:
            idx = self._sim_index.get(recipe_id, 0) % len(candidate_lots)
            self._sim_index[recipe_id] = idx + 1
            chosen_id = candidate_lots[idx]
            rows = self._load_lot_rows(chosen_id)
            if len(rows) >= 20:
                arr = np.asarray(rows, dtype=float)
                lot_meta = self.db["lots"][chosen_id]
                stored_ch = lot_meta.get("channels")
                if stored_ch:
                    sim_ch = tuple(c for c in ("red", "green", "blue") if c in stored_ch)
                else:
                    sim_ch = tuple(
                        c for c, col_i in (("red", 1), ("green", 2), ("blue", 3)) if np.any(arr[:, col_i] > 0)
                    )
                self._sim_curve = arr
                self._sim_channels = sim_ch or ("red", "green", "blue")
                self._sim_scale = float(self._sim_rng.uniform(0.96, 1.04))
                return
        self._sim_curve = None
        self._sim_channels = ("red", "green", "blue")
        self._sim_scale = 1.0

    def generate_sample(self, now_s: float) -> tuple[float, float, float]:
        """Gera leitura RGB (R, G, B) realista para o lote ativo na estação local."""
        with self._lock:
            elapsed = max(0.0, now_s - self._origin_s)
            curve = self._sim_curve
            sim_ch = self._sim_channels
            scale = self._sim_scale

        if curve is not None and len(curve) >= 2:
            t_query = elapsed * scale
            t_col = curve[:, 0]
            t_clamped = min(max(t_query, float(t_col[0])), float(t_col[-1]))
            r = float(np.interp(t_clamped, t_col, curve[:, 1]))
            g = float(np.interp(t_clamped, t_col, curve[:, 2]))
            b = float(np.interp(t_clamped, t_col, curve[:, 3]))
            noise = self._sim_rng.normal(1.0, 0.0025, size=3)
            r = max(1.0, r * float(noise[0])) if ("red" in sim_ch and r > 0) else 0.0
            g = max(1.0, g * float(noise[1])) if ("green" in sim_ch and g > 0) else 0.0
            b = max(1.0, b * float(noise[2])) if ("blue" in sim_ch and b > 0) else 0.0
            return (r, g, b)

        # Curva sintética padrão quando a receita ainda não possui séries reais
        progress = 1.0 / (1.0 + math.exp(-(elapsed - 750.0) / 150.0))
        drift = 0.08 * math.sin(elapsed / 90.0)
        r = 1200.0 + 950.0 * progress + 8.0 * drift
        g = 420.0 + 90.0 * progress + 4.0 * drift
        b = 760.0 + 210.0 * progress + 6.0 * drift
        return (r, g, b)

    @staticmethod
    def _bundle_red_baseline(bundle: RecipeBundle | None) -> float | None:
        if bundle is None or "red" not in bundle.profile.available_channels:
            return None
        vals: list[float] = []
        for row in bundle.validation_per_trial:
            sub = row.get("sub_full")
            if sub is not None and "red_clean" in sub.columns and len(sub) > 0:
                vals.append(float(np.median(sub["red_clean"].iloc[: min(15, len(sub))])))
        return float(np.median(vals)) if vals else None

    # ------------------------------------------------------------------
    # Aquisição e inferência causal em tempo real
    # ------------------------------------------------------------------
    def sample(self, now_s: float, r: float, g: float, b: float) -> None:
        with self._lock:
            if not self._running:
                return
            t_s = max(0.0, float(now_s - self._origin_s))
            lot = self.db["lots"][self._running]
            row = [t_s, float(r), float(g), float(b)]
            self._active_rows.append(row)
            try:
                self._append_lot_row(self._running, row)
            except OSError:
                lot["state"] = "storage_error"
                self._running = ""
                self._active_bundle = None
                self._active_red_baseline = None
                self._persist()
                return

            lot["count"] = len(self._active_rows)
            lot["end"] = t_s
            ch_vals = {"red": r, "green": g, "blue": b}
            if self._active_bundle is not None and self._active_bundle.profile.available_channels:
                req_channels = tuple(self._active_bundle.profile.available_channels)
            elif lot.get("channels"):
                req_channels = tuple(lot["channels"])
            else:
                req_channels = ()

            if req_channels:
                good = all(ch_vals[ch] > 0 for ch in req_channels)
            else:
                good = r > 0 or g > 0 or b > 0

            if not good:
                lot["faults"] = int(lot.get("faults", 0)) + 1
                lot["sensor_ok"] = False
            else:
                lot["sensor_ok"] = True
                if not lot.get("channels"):
                    lot["channels"] = [ch for ch in ("red", "green", "blue") if ch_vals[ch] > 0]
                self._maybe_infer_locked(lot, t_s)
            self._check_duration_locked(now_s)

    def _maybe_infer_locked(self, lot: dict[str, Any], t_s: float) -> None:
        if self._active_bundle is None:
            return
        # Após disparar o alerta de corte, congela previsão e faixa (sem deriva pós-corte)
        if float(lot.get("alarm", -1.0)) >= 0.0:
            lot["stage"] = "CORTE"
            return
        if len(self._active_rows) < 6 or (t_s - self._last_infer_s) < 5.0:
            return
        self._last_infer_s = t_s
        arr = np.asarray(self._active_rows, dtype=float)
        t_min_arr = arr[:, 0] / 60.0
        t0_min = float(t_min_arr[0])
        t_now_min = float(t_min_arr[-1])

        avail_ch = tuple(self._active_bundle.profile.available_channels) or ("red", "green", "blue")
        col_idx = {"red": 1, "green": 2, "blue": 3}
        df_data: dict[str, Any] = {"time_min": t_min_arr}
        for ch in avail_ch:
            df_data[ch] = arr[:, col_idx[ch]]
        prefix_df = pd.DataFrame(df_data)

        # Guarda de inserção de placa e warmup idêntica ao _simulate_trial do RecipeRouter
        if "red" in prefix_df.columns:
            t_plate, start_idx = detect_plate_insertion_causal(prefix_df)
            if start_idx == 0 and self._active_red_baseline is not None:
                red_vals = prefix_df["red"].to_numpy(dtype=float)
                r_init = float(np.median(red_vals[: min(5, len(red_vals))]))
                expected_thr: float | None = None
                if r_init < 2000.0:
                    expected_thr = 3000.0
                elif 3500.0 <= r_init <= 5500.0:
                    expected_thr = 2.5 * r_init
                if expected_thr is not None and self._active_red_baseline >= expected_thr:
                    # Aguarda a inserção física da placa antes de iniciar previsões
                    return
        else:
            t_plate = t0_min

        t_start_min = max(t0_min + 4.0, t_plate + 2.0)
        if t_now_min < t_start_min:
            return

        try:
            fc = self._active_bundle.predict_realtime(prefix_df)
        except Exception:
            return

        if not (np.isfinite(fc.point_min) and np.isfinite(fc.low_min) and np.isfinite(fc.high_min)):
            return
        if fc.point_min < 0.0:
            return

        point_s = round(float(fc.point_min * 60.0), 2)
        low_s = round(max(0.0, float(fc.low_min * 60.0)), 2)
        high_s = round(max(low_s, float(fc.high_min * 60.0)), 2)
        lot["forecast"] = point_s
        lot["forecast_low"] = low_s
        lot["forecast_high"] = high_s

        if fc.pre_alert_triggered and float(lot.get("pre_alert", -1.0)) < 0:
            lot["pre_alert"] = round(t_s, 2)
        if fc.alarm_triggered and float(lot.get("alarm", -1.0)) < 0:
            lot["alarm"] = round(t_s, 2)
            lot["stage"] = "CORTE"
            self._persist()
            return

        # Mantém estágio monotônico uma vez disparado pré-alerta ou alerta
        if float(lot.get("alarm", -1.0)) >= 0:
            lot["stage"] = "CORTE"
        elif float(lot.get("pre_alert", -1.0)) >= 0:
            lot["stage"] = "PRE_ALERTA"
        else:
            lot["stage"] = str(fc.stage)

    def _check_duration_locked(self, now_s: float) -> None:
        if not self._running:
            return
        lot = self.db["lots"][self._running]
        if (now_s - self._origin_s) >= float(lot["duration"]):
            lot["state"] = "closed"
            self._lot_cache[self._running] = list(self._active_rows)
            self._running = ""
            self._active_rows = []
            self._active_bundle = None
            self._active_red_baseline = None
            self._persist()

    def tick(self, now_s: float) -> None:
        with self._lock:
            self._check_duration_locked(now_s)

    # ------------------------------------------------------------------
    # Calibração Evangelion (síncrona ou via thread de fundo no servidor)
    # ------------------------------------------------------------------
    def begin_calibration_job(self, q: dict[str, Any]) -> dict[str, Any]:
        """Valida credencial e prepara snapshot dos lotes para calibrar sem bloquear o lock."""
        with self._lock:
            self._require(not self.storage_failed, "Armazenamento indisponível. Reinicie a estação.")
            self._require(
                bool(self.admin_key) and q.get("key", "") == self.admin_key,
                "Credencial administrativa inválida.",
            )
            self._require(not self._running, "Finalize o lote antes de calibrar.")
            self._require(not self._calibrating, "Já existe uma calibração em andamento.")

            recipe_id = str(q.get("recipe", ""))
            self._require(recipe_id in self.db["recipes"], "Receita desconhecida.")
            recipe = self.db["recipes"][recipe_id]
            trials, revisions = self._eligible_training_trials(recipe_id)
            self._require(
                len(trials) >= 3,
                f"Dados insuficientes: encontrados {len(trials)} lotes válidos anotados (mínimo: 3; recomendado: 5+).",
            )

            objective_mode = str(q.get("objective_mode", "precisao"))
            if objective_mode not in {"precisao", "seguro"}:
                raise ValueError("Modo de objetivo deve ser 'precisao' ou 'seguro'.")

            use_genetic = bool(q.get("use_genetic", False))
            ga_pop = max(8, min(500, int(q.get("ga_pop", 48))))
            ga_generations = max(2, min(300, int(q.get("ga_generations", 25))))
            ga_max_minutes = max(0.2, min(120.0, float(q.get("ga_max_minutes", 10.0))))
            ga_seed = int(q.get("ga_seed", 42))

            self._calibrating = True
            self._calibration_recipe = recipe_id
            self._calibration_progress = "Iniciando calibração Evangelion..."
            self._calibration_error = ""

            return {
                "recipe_id": recipe_id,
                "recipe_snapshot": json.loads(json.dumps(recipe)),
                "trials": trials,
                "revisions": revisions,
                "training_lot_ids": sorted(revisions.keys()),
                "objective_mode": objective_mode,
                "use_genetic": use_genetic,
                "ga_pop": ga_pop,
                "ga_generations": ga_generations,
                "ga_max_minutes": ga_max_minutes,
                "ga_seed": ga_seed,
                "version_num": len(recipe.get("versions", [])) + 1,
                "period_s": self.period_s,
            }

    def execute_calibration_job(self, job: dict[str, Any]) -> dict[str, Any]:
        """Executa o RecipeRouter (+ GA opcional) fora do lock e commita a versão gerada."""
        def on_progress(msg: str) -> None:
            with self._lock:
                self._calibration_progress = msg

        t0 = time.perf_counter()
        try:
            router = RecipeRouter(objective_mode=job["objective_mode"])
            bundle = router.route(
                job["trials"],
                recipe_name=job["recipe_id"],
                show_all=False,
                use_genetic=job["use_genetic"],
                ga_pop=job["ga_pop"],
                ga_generations=job["ga_generations"],
                ga_max_minutes=job["ga_max_minutes"],
                ga_seed=job["ga_seed"],
                progress_callback=on_progress,
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)

            on_progress("Salvando bundle, relatório e gráficos...")
            safe_r = _safe_name(job["recipe_id"])
            ver_dir = self.output_dir / safe_r / f"v{job['version_num']}"
            latest_dir = self.output_dir / safe_r
            pkl_path = bundle.save(ver_dir)
            latest_dir.mkdir(parents=True, exist_ok=True)
            for item in ver_dir.iterdir():
                if item.is_file():
                    shutil.copy2(item, latest_dir / item.name)

            win = next(c for c in bundle.ranking if c.candidate_id == bundle.winner_id)
            tol_s = float(job["recipe_snapshot"]["tol"])
            cov_req = float(job["recipe_snapshot"].get("coverage", 1.0))
            within_req = float(job["recipe_snapshot"].get("within", 0.8))
            abs_errs_s = [float(r["abs_err_min"]) * 60.0 for r in bundle.validation_per_trial]
            within_tol = float(np.mean([e <= tol_s for e in abs_errs_s])) if abs_errs_s else 0.0
            coverage = (
                float(
                    np.mean(
                        [bool(r.get("alarm_triggered", not r.get("missed_before_cut", False))) for r in bundle.validation_per_trial]
                    )
                )
                if bundle.validation_per_trial
                else 0.0
            )
            meets_criteria = (coverage + 1e-9 >= cov_req) and (within_tol + 1e-9 >= within_req)
            alerts_list = list(bundle.alerts)
            if not meets_criteria:
                alerts_list.append(
                    f"Critério da receita não atingido na validação: cobertura {coverage*100:.0f}% (meta {cov_req*100:.0f}%), "
                    f"dentro de ±{tol_s:.0f}s: {within_tol*100:.0f}% (meta {within_req*100:.0f}%)."
                )

            ranking_compact = [
                {
                    "candidate_id": c.candidate_id,
                    "source": c.source,
                    "prep_name": c.prep_name,
                    "composite_score": round(c.composite_score, 4),
                    "mae_min": round(c.mae_alarm, 4),
                    "mae_h2_min": round(c.mae_h2, 4),
                    "p90_min": round(c.p90_err, 4),
                    "within_1m_pct": round(c.within_1m_pct, 1),
                    "miss_pct": round(c.miss_pct, 1),
                }
                for c in bundle.ranking[:10]
            ]

            genetic_meta = None
            if bundle.genetic_summary is not None:
                gs = bundle.genetic_summary
                genetic_meta = {
                    "pop_size": gs["pop_size"],
                    "generations_run": gs["generations_run"],
                    "total_unique_evaluated": gs["total_unique_evaluated"],
                    "elapsed_sec": round(float(gs["elapsed_sec"]), 2),
                    "best_ga_id": gs["best_ga_id"],
                    "best_ga_score": round(float(gs["best_ga_score"]), 4),
                    "best_ga_mae_min": round(float(gs["best_ga_mae"]), 4),
                }

            version_entry: dict[str, Any] = {
                "engine": "evangelion",
                "version": job["version_num"],
                "winner_id": bundle.winner_id,
                "winner_source": bundle.winner_source,
                "winner_model_name": bundle.winner_model_name,
                "winner_prep": {
                    "name": bundle.winner_prep.name,
                    "primary_channel": bundle.winner_prep.primary_channel,
                    "baseline_window": list(bundle.winner_prep.baseline_window),
                    "norm_mode": bundle.winner_prep.norm_mode,
                    "smoother": bundle.winner_prep.smoother,
                    "despike": bundle.winner_prep.despike,
                },
                "objective_mode": bundle.objective_mode,
                "use_genetic": job["use_genetic"],
                "validation_mode": bundle.profile.validation_mode,
                "primary_channel": bundle.profile.primary_channel,
                "beat_fixed_clock": bool(bundle.beat_fixed_clock),
                "occam_applied": bool(bundle.occam_applied),
                "router_best_id": bundle.router_best_id,
                "router_best_score": round(float(bundle.router_best_score), 4),
                "alerts": alerts_list,
                "bundle_path": str(pkl_path),
                "output_dir": str(ver_dir),
                "calibration_ms": elapsed_ms,
                "period_s": job["period_s"],
                "temperature": job["recipe_snapshot"]["temperature"],
                "rennet": job["recipe_snapshot"]["rennet"],
                "tolerance_s": tol_s,
                "training_lot_ids": job["training_lot_ids"],
                "annotations": job["revisions"],
                "eligible": bool(meets_criteria),
                "validation": {
                    "lots": int(bundle.profile.n_trials),
                    "days": int(bundle.profile.n_days),
                    "coverage": round(coverage, 4),
                    "within": round(within_tol, 4),
                    "meets_criteria": bool(meets_criteria),
                    "within_1m_pct": round(float(win.within_1m_pct), 1),
                    "miss_pct": round(float(win.miss_pct), 1),
                    "mae_s": round(float(win.mae_alarm * 60.0), 2),
                    "mae_min": round(float(win.mae_alarm), 4),
                    "mae_h2_min": round(float(win.mae_h2), 4),
                    "p90_s": round(float(win.p90_err * 60.0), 2),
                    "p90_min": round(float(win.p90_err), 4),
                    "max_err_s": round(float(win.max_err * 60.0), 2),
                    "bias_s": round(float(win.bias * 60.0), 2),
                    "composite_score": round(float(win.composite_score), 4),
                },
                "ranking": ranking_compact,
                "genetic": genetic_meta,
            }

            with self._lock:
                recipe = self.db["recipes"][job["recipe_id"]]
                recipe["versions"].append(version_entry)
                self._calibrating = False
                self._calibration_progress = f"Concluída: {bundle.winner_id} ({bundle.winner_source})"
                self._calibration_error = ""
                self._persist()
            return version_entry
        except Exception as exc:
            with self._lock:
                self._calibrating = False
                self._calibration_progress = ""
                self._calibration_error = str(exc)
            raise

    # ------------------------------------------------------------------
    # Despachante principal do protocolo JSON WebSocket
    # ------------------------------------------------------------------
    @staticmethod
    def _require(condition: bool, msg: str) -> None:
        if not condition:
            raise ValueError(msg)

    def handle(self, q: dict[str, Any], now_s: float) -> dict[str, Any]:
        try:
            op = str(q["op"])
            with self._lock:
                if op == "status":
                    return {
                        "ok": True,
                        "device": self.device_name,
                        "running": self._running,
                        "period_s": self.period_s,
                        "free_bytes": self.free_bytes(),
                        "storage_fault": self.storage_failed,
                        "calibrating": self._calibrating,
                        "calibration_recipe": self._calibration_recipe,
                        "calibration_progress": self._calibration_progress,
                        "calibration_error": self._calibration_error,
                        "recipes": self.db["recipes"],
                        "lots": self.db["lots"],
                    }

                if op == "read":
                    lot_id = str(q["lot"])
                    self._require(lot_id in self.db["lots"], "Lote desconhecido.")
                    frm = int(q.get("from", 0))
                    self._require(0 <= frm <= 360000, "Sequência inválida.")
                    rows = self._load_lot_rows(lot_id)
                    chunk = rows[frm : frm + 64]
                    return {"ok": True, "lot": lot_id, "from": frm, "rows": chunk}

                self._require(not self.storage_failed, "Armazenamento indisponível. Reinicie a estação.")
                if op not in {"start", "stop", "mark"}:
                    self._require(
                        bool(self.admin_key) and q.get("key", "") == self.admin_key,
                        "Credencial administrativa inválida.",
                    )

                req = str(q.get("request", ""))
                self._require(0 < len(req) <= 64, "Identificador inválido.")
                if req in self.db["requests"]:
                    return self.db["requests"][req]

                recipe_id = str(q.get("recipe", ""))
                recipes = self.db["recipes"]
                extra_reply: dict[str, Any] = {}

                if op == "configure":
                    self._require(not self._running, "Finalize o lote.")
                    val = int(q["period_s"])
                    self._require(1 <= val <= 10, "Intervalo permitido de 1 a 10 s.")
                    self.db["period_s"] = val

                elif op == "recipe":
                    self._require(not self._running, "Lote em andamento.")
                    self._require(0 < len(recipe_id) <= 64, "Nome inválido.")
                    temp = float(q["temperature"])
                    rennet = float(q["rennet"])
                    tol = float(q["tol"])
                    cov = float(q["coverage"])
                    within = float(q["within"])
                    self._require(
                        rennet > 0 and tol > 0 and 0 < cov <= 1 and 0 < within <= 1,
                        "Parâmetros inválidos.",
                    )
                    r = recipes.get(recipe_id)
                    if r is None:
                        r = {"versions": []}
                        recipes[recipe_id] = r
                    r.update(
                        {
                            "id": recipe_id,
                            "temperature": temp,
                            "rennet": rennet,
                            "tol": tol,
                            "coverage": cov,
                            "within": within,
                            "archived": False,
                            "active": int(r.get("active", 0)),
                        }
                    )

                elif op == "import_folder":
                    folder_str = str(q.get("path", "")).strip()
                    self._require(bool(folder_str), "Informe o caminho da pasta da receita.")
                    info = self.import_recipe_folder(folder_str, recipe_name=recipe_id or None)
                    extra_reply.update(info)

                elif op == "archive":
                    self._require(not self._running, "Finalize o lote antes de alterar o modelo.")
                    self._require(recipe_id in recipes, "Receita desconhecida.")
                    recipes[recipe_id]["archived"] = True

                elif op == "calibrate":
                    # Execução síncrona quando chamado diretamente por Station.handle()
                    job = self.begin_calibration_job(q)
                    self._lock.release()
                    try:
                        ver = self.execute_calibration_job(job)
                    finally:
                        self._lock.acquire()
                    extra_reply["version"] = ver["version"]
                    extra_reply["winner_id"] = ver["winner_id"]
                    extra_reply["winner_source"] = ver["winner_source"]

                elif op == "release":
                    self._require(not self._running, "Finalize o lote antes de alterar o modelo.")
                    self._require(not self._calibrating, "Aguarde a calibração terminar.")
                    self._require(recipe_id in recipes, "Receita desconhecida.")
                    r = recipes[recipe_id]
                    n = int(q["version"])
                    self._require(1 <= n <= len(r["versions"]), "Versão inválida.")
                    v = r["versions"][n - 1]
                    bundle_path = Path(v["bundle_path"])
                    self._require(bundle_path.exists(), "Arquivo recipe_bundle.pkl da versão não encontrado.")

                    # Avaliar lotes cegos prospectivos (se houver)
                    trained_ids = set(v.get("training_lot_ids", []))
                    prospective_trials: list[SeriesTrial] = []
                    for lid, lot in self.db["lots"].items():
                        if (
                            lid not in trained_ids
                            and lot.get("recipe") == recipe_id
                            and lot.get("state") == "closed"
                            and int(lot.get("version", 0)) == 0
                            and int(lot.get("faults", 0)) == 0
                            and lot.get("annotations")
                        ):
                            tr = self._lot_to_trial(lid, lot)
                            if tr is not None:
                                prospective_trials.append(tr)

                    if prospective_trials:
                        bundle = RecipeBundle.load(bundle_path)
                        tol_s = float(r["tol"])
                        cov_req = float(r.get("coverage", 1.0))
                        within_req = float(r.get("within", 0.8))
                        abs_errs_s = []
                        hits = 0
                        alarms = 0
                        for tr in prospective_trials:
                            sim_row, _ = _simulate_trial(bundle.model, tr)
                            err_s = float(sim_row["abs_err_min"]) * 60.0
                            abs_errs_s.append(err_s)
                            if bool(sim_row.get("alarm_triggered", not sim_row.get("missed_before_cut", False))):
                                alarms += 1
                            if err_s <= tol_s:
                                hits += 1
                        pros_cov = alarms / len(prospective_trials)
                        pros_within = hits / len(prospective_trials)
                        pros_meets = (pros_cov + 1e-9 >= cov_req) and (pros_within + 1e-9 >= within_req)
                        v["prospective"] = {
                            "lots": len(prospective_trials),
                            "hits": hits,
                            "coverage": round(pros_cov, 4),
                            "within": round(pros_within, 4),
                            "mae_s": round(float(np.mean(abs_errs_s)), 2),
                            "meets_criteria": bool(pros_meets),
                            "exploratory": False,
                        }
                        if not pros_meets:
                            warn_msg = (
                                f"Validação prospectiva abaixo dos critérios da receita "
                                f"(cobertura {pros_cov*100:.0f}% vs {cov_req*100:.0f}%, "
                                f"dentro de ±{tol_s:.0f}s: {pros_within*100:.0f}% vs {within_req*100:.0f}%)."
                            )
                            extra_reply["prospective_warning"] = warn_msg
                            if warn_msg not in v.setdefault("alerts", []):
                                v["alerts"].append(warn_msg)
                        extra_reply["prospective_meets_criteria"] = bool(pros_meets)
                    else:
                        v["prospective"] = {"lots": 0, "exploratory": True}

                    r["active"] = n
                    extra_reply["exploratory"] = bool(v["prospective"].get("exploratory", False))

                elif op == "start":
                    self._require(not self._running, "Já existe um lote em andamento.")
                    self._require(not self._calibrating, "Aguarde a calibração terminar.")
                    self._require(recipe_id in recipes, "Receita indisponível.")
                    r = recipes[recipe_id]
                    self._require(not r.get("archived", False), "Receita arquivada.")
                    production = bool(q.get("production", False))
                    version = int(r.get("active", 0)) if production else 0
                    self._require((not production) or version > 0, "Receita sem modelo liberado.")

                    bundle: RecipeBundle | None = None
                    if version > 0:
                        ver_meta = r["versions"][version - 1]
                        bundle_path = Path(ver_meta["bundle_path"])
                        self._require(bundle_path.exists(), "Bundle do modelo ativo ausente no disco.")
                        bundle = RecipeBundle.load(bundle_path)

                    duration = int(q.get("duration", 3600))
                    self._require(1 <= duration <= 86400, "Duração inválida.")

                    lot_num = len(self.db["lots"]) + 1
                    lot_id = f"L{lot_num}"
                    while lot_id in self.db["lots"]:
                        lot_num += 1
                        lot_id = f"L{lot_num}"

                    self._running = lot_id
                    self._origin_s = float(now_s)
                    self._active_rows = []
                    self._active_bundle = bundle
                    self._active_red_baseline = self._bundle_red_baseline(bundle)
                    self._last_infer_s = -1e9
                    self._prepare_simulation_curve(recipe_id)
                    lot_channels = (
                        list(bundle.profile.available_channels)
                        if (bundle is not None and bundle.profile.available_channels)
                        else list(self._sim_channels)
                    )

                    self.db["lots"][lot_id] = {
                        "recipe": recipe_id,
                        "temperature": r["temperature"],
                        "rennet": r["rennet"],
                        "period_s": self.period_s,
                        "version": version,
                        "state": "open",
                        "duration": duration,
                        "count": 0,
                        "end": 0.0,
                        "alarm": -1.0,
                        "pre_alert": -1.0,
                        "forecast": -1.0,
                        "forecast_low": -1.0,
                        "forecast_high": -1.0,
                        "stage": "AGUARDANDO",
                        "sensor_ok": False,
                        "faults": 0,
                        "synthetic": self._sim_curve is None,
                        "channels": lot_channels,
                        "annotations": [],
                    }

                elif op == "mark":
                    lot_id = str(q["lot"])
                    self._require(lot_id in self.db["lots"], "Lote desconhecido.")
                    lot = self.db["lots"][lot_id]
                    s_val = float(q.get("s", lot["end"]))
                    self._require(0.0 <= s_val <= float(lot["end"]) + 1e-6, "Marcação fora da série.")
                    lot["annotations"].append({"s": round(s_val, 2), "source": "operator"})

                elif op == "stop":
                    self._require(bool(self._running) and str(q.get("lot", "")) == self._running, "Lote incorreto.")
                    self.db["lots"][self._running]["state"] = "closed"
                    self._lot_cache[self._running] = list(self._active_rows)
                    self._running = ""
                    self._active_rows = []
                    self._active_bundle = None
                    self._active_red_baseline = None

                else:
                    raise ValueError(f"Operação desconhecida: {op}")

                reply: dict[str, Any] = {"ok": True, "running": self._running, **extra_reply}
                self.db["requests"][req] = reply
                # Mantém histórico de requests enxuto
                if len(self.db["requests"]) > 256:
                    for old_k in list(self.db["requests"].keys())[:-128]:
                        self.db["requests"].pop(old_k, None)
                self._persist()
                return reply
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
