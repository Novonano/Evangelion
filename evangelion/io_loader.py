"""Leitor universal de séries temporais de uma receita a partir de uma subpasta.

Formatos aceitos automaticamente dentro da pasta de entrada:
  1. Formato padrão simples (recomendado para novas receitas):
     - Arquivos `.txt` ou `.csv` (separador `;` ou `,`, com ou sem cabeçalho `===== LOG =====`).
     - Colunas esperadas: `t(min)` / `time_min` + `Blue` (ou `Red`, `Green`, `Blue`).
     - Metadados opcionais em `metadata.csv` (ou `ensaios.csv`) com colunas:
       `arquivo` (ou `trial_id`), `corte_min` (ou `cut_min`), e opcional `data` (`day`),
       `corte_relativo_placa` (`true`/`false`), `temperatura_c`.
     - Se não houver `metadata.csv` nem coluna de marcação no arquivo, usa o último instante da coleta.
  2. Formatos legados compatíveis com a pasta `Dados/` (`Sep9`, `Sep23`, `Oct30`, `Nov18`, `Dec2`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import numpy as np
import openpyxl
import pandas as pd


@dataclass
class SeriesTrial:
    trial_id: str
    df: pd.DataFrame          # colunas: time_min, e ao menos uma entre blue, red, green
    cut_min: float            # tempo de corte na escala do arquivo (time_min)
    cut_source: str           # "annotated" | "last_timestamp"
    channels: tuple[str, ...] # ex.: ("red", "green", "blue") ou ("blue",)
    day_id: str | None = None
    temperature_c: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {}
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in {"t(min)", "time_min", "tempo", "time", "t"}:
            col_map[c] = "time_min"
        elif cl in {"time_s", "t(s)", "tempo_s"}:
            col_map[c] = "time_s"
        elif cl in {"red", "r", "vermelho"}:
            col_map[c] = "red"
        elif cl in {"green", "g", "verde"}:
            col_map[c] = "green"
        elif cl in {"blue", "b", "azul"}:
            col_map[c] = "blue"
        elif "corte" in cl or "cut" in cl:
            col_map[c] = "cut_marker"
    return df.rename(columns=col_map)


def _clean_series_df(df: pd.DataFrame) -> tuple[pd.DataFrame, tuple[str, ...], float | None]:
    df = _normalize_columns(df)
    if "time_min" not in df.columns and "time_s" in df.columns:
        df = df.copy()
        df["time_min"] = pd.to_numeric(df["time_s"], errors="coerce") / 60.0
    cut_from_marker: float | None = None
    if "cut_marker" in df.columns:
        marked = df.loc[df["cut_marker"].notna()]
        if len(marked) >= 1:
            t_mark = pd.to_numeric(marked["time_min"], errors="coerce").dropna()
            if not t_mark.empty:
                cut_from_marker = float(t_mark.iloc[0])

    avail = [c for c in ("red", "green", "blue") if c in df.columns]
    if "time_min" not in df.columns or not avail:
        raise ValueError(f"Colunas insuficientes: {list(df.columns)}")

    cols = ["time_min", *avail]
    out = df[cols].copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["time_min", avail[0]])
    out = out.sort_values("time_min").groupby("time_min", as_index=False).mean()
    out = out.reset_index(drop=True)

    # Se houver remoção da placa no final (Red cai de >3000 para <2500 após ter subido), truncar retirada
    if "red" in out.columns and len(out) > 120:
        high = out.index[out["red"] > 3000]
        if len(high) > 0:
            after = out.loc[high[0] :]
            drops = after.index[after["red"] < 2500]
            if len(drops) > 0 and drops[0] > high[0] + 100:
                out = out.loc[: drops[0] - 1].reset_index(drop=True)

    return out, tuple(avail), cut_from_marker


def _read_tabular_series(path: Path) -> pd.DataFrame:
    lines = path.read_text(errors="replace").splitlines()
    header_idx = None
    sep = ";"
    for i, line in enumerate(lines[:20]):
        s = line.strip()
        if any(k in s.lower() for k in ("t(min)", "time_min", "time_s", "t(s)", "tempo")):
            header_idx = i
            sep = ";" if s.count(";") >= s.count(",") else ","
            break
    if header_idx is not None:
        return pd.read_csv(path, sep=sep, skiprows=header_idx)
    # Sem cabeçalho: detectar separador na primeira linha numérica
    first = next((l.strip() for l in lines if l.strip()), "")
    sep = ";" if first.count(";") >= first.count(",") else ","
    raw = pd.read_csv(path, sep=sep, header=None)
    if raw.shape[1] >= 4:
        raw = raw.iloc[:, :4]
        raw.columns = ["time_min", "red", "green", "blue"]
    elif raw.shape[1] == 2:
        raw.columns = ["time_min", "blue"]
    return raw


def _try_load_legacy_xlsx(folder: Path) -> list[SeriesTrial] | None:
    """Detecta automaticamente planilhas no formato das 5 campanhas de Dados/."""
    xlsxs = sorted(folder.glob("*.xlsx"))
    if not xlsxs:
        return None
    xlsx = xlsxs[0]
    xl = pd.ExcelFile(xlsx)
    sheets = xl.sheet_names

    # Caso 1: Dec2 ("Ensaios" + "Análise do sensor" + Log*.txt)
    if "Ensaios" in sheets and "Análise do sensor" in sheets:
        wb = openpyxl.load_workbook(xlsx, data_only=True)
        ws = wb["Ensaios"]
        info_map: dict[str, dict[str, Any]] = {}
        for r in range(11, ws.max_row + 1):
            name = ws.cell(r, 1).value
            cut_v = ws.cell(r, 4).value
            if name and cut_v is not None and str(name).lower().startswith("log"):
                info_map[str(name).strip().lower()] = {
                    "day": str(ws.cell(r, 2).value)[:10] if ws.cell(r, 2).value else None,
                    "cut_visual": float(cut_v),
                }
        trials: list[SeriesTrial] = []
        for p in sorted(folder.glob("Log*.txt")):
            key = p.stem.lower()
            if key not in info_map:
                continue
            df, chs, _ = _clean_series_df(_read_tabular_series(p))
            high = df.index[df["red"] > 3000] if "red" in df.columns else []
            t_plate = float(df.loc[high[0], "time_min"]) if len(high) > 0 else float(df["time_min"].iloc[0])
            trials.append(
                SeriesTrial(
                    trial_id=key,
                    df=df,
                    cut_min=t_plate + info_map[key]["cut_visual"],
                    cut_source="annotated",
                    channels=chs,
                    day_id=info_map[key]["day"],
                    metadata={"cut_relative_to_plate": True},
                )
            )
        return trials if trials else None

    # Caso 2: Nov18 (abas "Rodada 1"..)
    rodadas = [s for s in sheets if s.lower().startswith("rodada")]
    if len(rodadas) >= 3:
        trials = []
        for s in rodadas:
            raw = pd.read_excel(xlsx, sheet_name=s)
            raw_use = raw.iloc[:, :5].copy()
            raw_use.columns = ["time_min", "red", "green", "blue", "cut_marker"]
            df, chs, cut_m = _clean_series_df(raw_use)
            if cut_m is None:
                cut_m = float(df["time_min"].iloc[-1])
                src = "last_timestamp"
            else:
                src = "annotated"
            trials.append(SeriesTrial(trial_id=s.replace(" ", "_"), df=df, cut_min=cut_m, cut_source=src, channels=chs))
        return trials

    # Caso 3: Oct30 ("Página1" com coluna ArquivoLog + Log*.txt)
    if "Página1" in sheets:
        p1 = pd.read_excel(xlsx, sheet_name="Página1")
        if "ArquivoLog" in p1.columns and "Tempo de Corte" in p1.columns:
            trials = []
            for p in sorted(folder.glob("Log*.txt")):
                m = re.match(r"Log(\d+)", p.name, re.IGNORECASE)
                if not m:
                    continue
                lname = f"log{m.group(1)}"
                rows = p1.loc[p1["ArquivoLog"].astype(str).str.lower() == lname]
                marked = rows.loc[rows["Tempo de Corte"].notna()]
                if len(marked) != 1:
                    continue
                cut_m = float(marked["tempo"].iloc[0])
                temps = pd.to_numeric(rows.get("temepratura Celsius", pd.Series(dtype=float)), errors="coerce").dropna()
                df, chs, _ = _clean_series_df(_read_tabular_series(p))
                trials.append(
                    SeriesTrial(
                        trial_id=lname,
                        df=df,
                        cut_min=cut_m,
                        cut_source="annotated",
                        channels=chs,
                        temperature_c=float(temps.mean()) if not temps.empty else None,
                    )
                )
            return trials if trials else None

        # Caso 4: Sep23 ("Página1" com "Ponto de Corte" + abas Log*)
        log_sheets = [s for s in sheets if s.startswith("Log")]
        if log_sheets:
            wb = openpyxl.load_workbook(xlsx, data_only=True)
            ws = wb["Página1"]
            cuts = []
            for r in range(1, ws.max_row + 1):
                lbl, val = ws.cell(r, 6).value, ws.cell(r, 7).value
                if isinstance(lbl, str) and "ponto de corte" in lbl.lower() and val is not None:
                    cuts.append(float(val))
            if len(cuts) == len(log_sheets):
                trials = []
                for s, cval in zip(log_sheets, cuts):
                    df, chs, _ = _clean_series_df(pd.read_excel(xlsx, sheet_name=s))
                    trials.append(SeriesTrial(trial_id=s, df=df, cut_min=cval, cut_source="annotated", channels=chs))
                return trials

    # Caso 5: Sep9 ("Agregado de dados")
    if "Agregado de dados" in sheets:
        raw = pd.read_excel(xlsx, sheet_name="Agregado de dados")
        b_cols = [c for c in raw.columns if "Blue" in str(c)]
        trials = []
        for col in b_cols:
            num = str(col).split(".")[0].strip()
            sub = raw[["t(min)", col]].rename(columns={"t(min)": "time_min", col: "blue"})
            df, chs, _ = _clean_series_df(sub)
            if len(df) >= 10:
                trials.append(
                    SeriesTrial(
                        trial_id=f"rep{num}",
                        df=df,
                        cut_min=float(df["time_min"].iloc[-1]),
                        cut_source="last_timestamp",
                        channels=chs,
                    )
                )
        return trials if trials else None

    return None


def _load_metadata_csv(folder: Path) -> dict[str, dict[str, Any]]:
    for cand in ("metadata.csv", "ensaios.csv", "cuts.csv"):
        p = folder / cand
        if p.exists():
            txt = p.read_text(errors="replace")
            sep = ";" if txt.splitlines()[0].count(";") > txt.splitlines()[0].count(",") else ","
            df = pd.read_csv(p, sep=sep)
            cols = {c.strip().lower(): c for c in df.columns}
            id_col = next((cols[k] for k in ("arquivo", "file", "trial_id", "ensaio", "id") if k in cols), None)
            cut_col = next((cols[k] for k in ("corte_min", "cut_min", "corte", "tempo_corte") if k in cols), None)
            day_col = next((cols[k] for k in ("data", "day", "lote", "batch") if k in cols), None)
            rel_col = next((cols[k] for k in ("corte_relativo_placa", "cut_relative_to_plate") if k in cols), None)
            if id_col is None:
                continue
            out = {}
            for _, row in df.iterrows():
                key = Path(str(row[id_col]).strip()).stem.lower()
                out[key] = {
                    "cut_min": float(row[cut_col]) if (cut_col and pd.notna(row[cut_col])) else None,
                    "day_id": str(row[day_col]).strip() if (day_col and pd.notna(row[day_col])) else None,
                    "cut_relative": bool(row[rel_col]) if (rel_col and pd.notna(row[rel_col])) else False,
                }
            return out
    return {}


def load_recipe_folder(folder: str | Path) -> list[SeriesTrial]:
    """Carrega todas as séries temporais de uma subpasta de receita."""
    folder = Path(folder)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Pasta de entrada não encontrada: {folder}")

    # 1. Tentar formato legado .xlsx se existir na pasta
    legacy = _try_load_legacy_xlsx(folder)
    if legacy is not None and len(legacy) >= 2:
        return legacy

    # 2. Formato genérico: arquivos .txt / .csv + metadata.csv opcional
    meta_map = _load_metadata_csv(folder)
    meta_names = {"metadata.csv", "ensaios.csv", "cuts.csv"}
    files = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".csv"} and p.name.lower() not in meta_names]
    )
    trials: list[SeriesTrial] = []
    for p in files:
        if "erro" in p.stem.lower():
            continue
        raw = _read_tabular_series(p)
        df, chs, cut_marker = _clean_series_df(raw)
        if len(df) < 10:
            continue
        key = p.stem.lower()
        meta = meta_map.get(key, {})
        day_id = meta.get("day_id")

        if meta.get("cut_min") is not None:
            cut_val = float(meta["cut_min"])
            if meta.get("cut_relative") and "red" in df.columns:
                high = df.index[df["red"] > 3000]
                if len(high) > 0:
                    cut_val += float(df.loc[high[0], "time_min"])
            cut_src = "annotated"
        elif cut_marker is not None:
            cut_val = cut_marker
            cut_src = "annotated"
        else:
            cut_val = float(df["time_min"].iloc[-1])
            cut_src = "last_timestamp"

        trials.append(
            SeriesTrial(
                trial_id=p.stem,
                df=df,
                cut_min=cut_val,
                cut_source=cut_src,
                channels=chs,
                day_id=day_id,
                metadata={"source_file": p.name},
            )
        )

    if len(trials) < 3:
        raise ValueError(f"Esperadas ao menos 3 séries válidas em {folder}; encontradas {len(trials)}.")
    return trials
