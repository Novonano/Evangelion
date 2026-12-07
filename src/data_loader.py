"""Carregamento unificado das cinco campanhas em Dados/ (Sep9, Sep23, Oct30, Nov18, Dec2).

Regra de rótulo de corte (ground truth):
- Quando há marcação explícita do ponto de corte (Sep23, Oct30, Nov18, Dec2), usa-se essa marcação.
- Quando não há marcação explícita (Sep9), usa-se o último instante da coleta.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import numpy as np
import openpyxl
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Dados"


@dataclass
class Trial:
    campaign: str
    trial_id: str
    df: pd.DataFrame  # colunas: time_min, blue, e opcionalmente red, green
    cut_min: float
    cut_source: str  # "annotated" ou "last_timestamp"
    has_rgb: bool
    temperature_c: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_id(self) -> str:
        return f"{self.campaign}/{self.trial_id}"


def _clean_numeric_df(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df[cols].copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["time_min", "blue"])
    out = out.sort_values("time_min").groupby("time_min", as_index=False).mean()
    return out.reset_index(drop=True)


def load_sep9(data_dir: Path = DATA_DIR) -> list[Trial]:
    """Carrega os 15 ensaios limpos de Sep9 da aba 'Agregado de dados'.
    Sem marcação explícita de corte -> usa o último instante da coleta.
    """
    xlsx = data_dir / "Sep9" / "Resultados testes 09-set.xlsx"
    raw = pd.read_excel(xlsx, sheet_name="Agregado de dados")
    blue_cols = [c for c in raw.columns if "Blue" in str(c)]
    trials: list[Trial] = []
    for col in blue_cols:
        num = str(col).split(".")[0].strip()
        sub = raw[["t(min)", col]].rename(columns={"t(min)": "time_min", col: "blue"})
        sub = _clean_numeric_df(sub, ["time_min", "blue"])
        if len(sub) < 10:
            continue
        cut_min = float(sub["time_min"].iloc[-1])
        trials.append(
            Trial(
                campaign="Sep9",
                trial_id=f"rep{num}",
                df=sub,
                cut_min=cut_min,
                cut_source="last_timestamp",
                has_rgb=False,
                metadata={"sensor": "legacy_blue", "cadence_min": float(np.median(np.diff(sub["time_min"])))},
            )
        )
    return trials


def load_sep23(data_dir: Path = DATA_DIR) -> list[Trial]:
    """Carrega os 6 ensaios de Sep23 da planilha 'Resultados testes 23-sep.xlsx'."""
    xlsx = data_dir / "Sep23" / "Resultados testes 23-sep.xlsx"
    wb = openpyxl.load_workbook(xlsx, data_only=True)
    ws = wb["Página1"]

    # Extrair os 6 pontos de corte em ordem na coluna 6/7
    cuts: list[float] = []
    for r in range(1, ws.max_row + 1):
        label = ws.cell(r, 6).value
        val = ws.cell(r, 7).value
        if isinstance(label, str) and "ponto de corte" in label.lower() and val is not None:
            cuts.append(float(val))

    sheet_names = [s for s in wb.sheetnames if s.startswith("Log")]
    if len(cuts) != len(sheet_names):
        raise ValueError(f"Sep23: {len(cuts)} cortes para {len(sheet_names)} abas ({sheet_names})")

    trials: list[Trial] = []
    for sname, cut_min in zip(sheet_names, cuts):
        df = pd.read_excel(xlsx, sheet_name=sname)
        col_map = {}
        for c in df.columns:
            cl = str(c).strip().lower()
            if cl == "t(min)":
                col_map[c] = "time_min"
            elif cl == "blue":
                col_map[c] = "blue"
            elif cl == "red":
                col_map[c] = "red"
            elif cl == "green":
                col_map[c] = "green"
        df = df.rename(columns=col_map)
        has_rgb = all(k in df.columns for k in ("red", "green", "blue"))
        cols = ["time_min", "red", "green", "blue"] if has_rgb else ["time_min", "blue"]
        clean = _clean_numeric_df(df, cols)
        if has_rgb:
            clean = clean.dropna(subset=["red", "green", "blue"]).reset_index(drop=True)
        trials.append(
            Trial(
                campaign="Sep23",
                trial_id=sname,
                df=clean,
                cut_min=cut_min,
                cut_source="annotated",
                has_rgb=has_rgb,
                metadata={
                    "sensor": "sep23_rgb" if has_rgb else "legacy_blue",
                    "cadence_min": float(np.median(np.diff(clean["time_min"]))),
                },
            )
        )
    return trials


def load_oct30(data_dir: Path = DATA_DIR) -> list[Trial]:
    """Carrega os 8 ensaios de Oct30 (logs .txt + planilha Repeticoes 30_10.xlsx)."""
    oct_dir = data_dir / "Oct30"
    meta = pd.read_excel(oct_dir / "Repeticoes 30_10.xlsx", sheet_name="Página1")
    trials: list[Trial] = []
    for path in sorted(oct_dir.glob("Log*.txt")):
        match = re.match(r"Log(\d+)", path.name, re.IGNORECASE)
        if not match:
            continue
        log_name = f"log{match.group(1)}"
        rows = meta.loc[meta["ArquivoLog"].astype(str).str.lower() == log_name]
        marked = rows.loc[rows["Tempo de Corte"].notna()]
        if len(marked) != 1:
            raise ValueError(f"Oct30/{log_name}: esperado 1 corte anotado, encontrados {len(marked)}")
        cut_min = float(marked["tempo"].iloc[0])

        temps = pd.to_numeric(rows["temepratura Celsius"], errors="coerce").dropna()
        temp_mean = float(temps.mean()) if not temps.empty else None

        lines = path.read_text(errors="replace").splitlines()
        header_idx = next(i for i, l in enumerate(lines[:15]) if l.strip().startswith("t(min)"))
        raw = pd.read_csv(path, sep=";", skiprows=header_idx).rename(
            columns={"t(min)": "time_min", "Red": "red", "Green": "green", "Blue": "blue"}
        )
        clean = _clean_numeric_df(raw, ["time_min", "red", "green", "blue"])
        trials.append(
            Trial(
                campaign="Oct30",
                trial_id=log_name,
                df=clean,
                cut_min=cut_min,
                cut_source="annotated",
                has_rgb=True,
                temperature_c=temp_mean,
                metadata={
                    "sensor": "qy31_oct30",
                    "cadence_min": float(np.median(np.diff(clean["time_min"]))),
                    "source_file": path.name,
                },
            )
        )
    return trials


def load_nov18(data_dir: Path = DATA_DIR) -> list[Trial]:
    """Carrega as 9 rodadas de Nov18 da planilha Repetiçoes 18.11.xlsx."""
    xlsx = data_dir / "Nov18" / "Repetiçoes 18.11.xlsx"
    xl = pd.ExcelFile(xlsx)
    rodada_sheets = [s for s in xl.sheet_names if s.startswith("Rodada")]
    trials: list[Trial] = []
    for sname in rodada_sheets:
        df = pd.read_excel(xlsx, sheet_name=sname)
        marked = df.loc[df.iloc[:, 4].notna()]
        if len(marked) != 1:
            raise ValueError(f"Nov18/{sname}: esperado 1 corte anotado, encontrados {len(marked)}")
        cut_min = float(marked.iloc[0, 0])
        raw = df.iloc[:, :4].copy()
        raw.columns = ["time_min", "red", "green", "blue"]
        clean = _clean_numeric_df(raw, ["time_min", "red", "green", "blue"])
        trials.append(
            Trial(
                campaign="Nov18",
                trial_id=sname.replace(" ", "_"),
                df=clean,
                cut_min=cut_min,
                cut_source="annotated",
                has_rgb=True,
                metadata={
                    "sensor": "qy31_std",
                    "cadence_min": float(np.median(np.diff(clean["time_min"]))),
                    "is_nov18_7": sname not in {"Rodada 1", "Rodada 6"},
                },
            )
        )
    return trials


def _read_dec2_txt(path: Path) -> pd.DataFrame:
    lines = path.read_text(errors="replace").splitlines()
    header_idx = next((i for i, l in enumerate(lines[:15]) if l.strip().startswith("t(min)")), None)
    if header_idx is not None:
        raw = pd.read_csv(path, sep=";", skiprows=header_idx)
        raw = raw.rename(columns={"t(min)": "time_min", "Red": "red", "Green": "green", "Blue": "blue"})
    else:
        raw = pd.read_csv(path, sep=";", header=None, names=["time_min", "red", "green", "blue"])
    return _clean_numeric_df(raw, ["time_min", "red", "green", "blue"])


def load_dec2(data_dir: Path = DATA_DIR) -> list[Trial]:
    """Carrega os 8 ensaios de Dec2 (Log16..Log23.txt + DADOS DOS ENSAIOS (revisado).xlsx).

    Nota importante sobre escala temporal de Dec2:
    Na planilha 'DADOS DOS ENSAIOS (revisado).xlsx', o corte visual é contado a partir
    da adição do coalho (~inserção da placa no sensor, salto de Red > 3000).
    Guardamos `cut_min` na escala do log (`t_plate + cut_visual_min`) E `cut_visual_min`
    nos metadados para consistência total com o tempo do log.
    """
    dec_dir = data_dir / "Dec2"
    xlsx = dec_dir / "DADOS DOS ENSAIOS (revisado).xlsx"
    wb = openpyxl.load_workbook(xlsx, data_only=True)
    ws_ens = wb["Ensaios"]
    ws_an = wb["Análise do sensor"]

    # Ler tabela de Ensaios (linhas 11..18)
    ensaios_info: dict[str, dict[str, Any]] = {}
    for r in range(11, 19):
        name = ws_ens.cell(r, 1).value
        if not name:
            continue
        ensaios_info[str(name).strip().lower()] = {
            "date": str(ws_ens.cell(r, 2).value)[:10],
            "order": int(ws_ens.cell(r, 3).value),
            "cut_visual_min": float(ws_ens.cell(r, 4).value),
            "plateau_min": float(ws_ens.cell(r, 5).value),
            "notes": str(ws_ens.cell(r, 7).value or ""),
        }

    # Ler inserção de placa de referência da aba Análise do sensor (linhas 4..11)
    for r in range(4, 12):
        name = ws_an.cell(r, 1).value
        if not name:
            continue
        key = str(name).strip().lower()
        if key in ensaios_info:
            ensaios_info[key]["ref_plate_min"] = float(ws_an.cell(r, 2).value)
            ensaios_info[key]["ref_R_at_cut"] = float(ws_an.cell(r, 4).value)

    trials: list[Trial] = []
    for path in sorted(dec_dir.glob("Log*.txt")):
        key = path.stem.lower()
        if key not in ensaios_info:
            continue
        info = ensaios_info[key]
        clean = _read_dec2_txt(path)

        # Detectar remoção da placa no final (ex.: Log22 cai de ~13000 para ~1000)
        high_idx = clean.index[clean["red"] > 3000]
        if len(high_idx) > 0:
            t_plate = float(clean.loc[high_idx[0], "time_min"])
            # Se no final cair abaixo de 3000 após ter ficado alto, truncar retirada da placa
            after_plate = clean.loc[high_idx[0] :]
            drops = after_plate.index[after_plate["red"] < 2500]
            if len(drops) > 0 and drops[0] > high_idx[0] + 100:
                clean = clean.loc[: drops[0] - 1].reset_index(drop=True)
        else:
            t_plate = float(clean["time_min"].iloc[0])

        # Corte na escala do log = t_plate + cut_visual_min
        cut_log_min = t_plate + info["cut_visual_min"]
        trials.append(
            Trial(
                campaign="Dec2",
                trial_id=key,
                df=clean,
                cut_min=cut_log_min,
                cut_source="annotated",
                has_rgb=True,
                temperature_c=34.0,
                metadata={
                    "sensor": "qy31_std",
                    "cadence_min": float(np.median(np.diff(clean["time_min"]))),
                    "cut_visual_min": info["cut_visual_min"],
                    "t_plate_detected": t_plate,
                    "ref_plate_min": info.get("ref_plate_min"),
                    "ref_R_at_cut": info.get("ref_R_at_cut"),
                    "date": info["date"],
                    "notes": info["notes"],
                },
            )
        )
    return trials


def load_all_campaigns(data_dir: Path = DATA_DIR) -> dict[str, list[Trial]]:
    return {
        "Sep9": load_sep9(data_dir),
        "Sep23": load_sep23(data_dir),
        "Oct30": load_oct30(data_dir),
        "Nov18": load_nov18(data_dir),
        "Dec2": load_dec2(data_dir),
    }
