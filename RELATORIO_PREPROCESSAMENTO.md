# Relatório — Ablação de Pré-processamento e Correção Óptica Causal

## 1. Objetivo

Avaliar sistematicamente o impacto de **31 pipelines de pré-processamento e correção estritamente causais** ([src/preprocessing_lab.py](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/src/preprocessing_lab.py)) aplicados **antes** dos algoritmos de previsão, mantendo fixos 3 algoritmos de referência:
1. **`Limiar_Red_Puro`** (regra física pura `R_norm >= R_corte`);
2. **`Campeã Precisão`** (`Huber direct_cut`, `compact_r_b_10`, `alpha=40`);
3. **`Campeã Alarme Seguro`** (`Huber direct_cut`, `all_24`, `alpha=8`, `15% KNN`, `margem=0,70`).

Avaliação em **4 protocolos**: `LOO_Dec2`, `LODO_Dec2` (`27/11 ↔ 01/12`), `Incremental_Nov18+Dec2` e `Transfer_Nov18 → Dec2`.

---

## 2. Descobertas por Eixo de Pré-processamento

| Eixo | Melhor Opção | Efeito Observado vs Baseline Atual (`00_Baseline_Atual`) | Explicação Física |
| :--- | :--- | :--- | :--- |
| **Janela de Baseline (`S_0`)** | **`[0,5 – 1,5]` min** pós-inserção | **Maior ganho de todo o estudo!** Precisão caiu `0,78 → 0,56 min`; `LODO` caiu `0,76 → 0,47 min`; Penalizado médio do Alarme Seguro caiu **`23,42 → 5,07 min`**; Limiar físico caiu `2,07 → 1,52 min` (`1,29 min` em `[1,0–3,0]`). | Logo após mergulhar a placa (`0–0,5 min`), há transiente térmico, bolhas e acomodação do leite (ex.: pico inicial em `Nov18/Rodada_2`). Esperar 0,5 min estabiliza `R_0` sem perder a fase lag. |
| **Correção Óptica** | **Beer-Lambert `1 + log(S/S_0)`** | Reduziu o CV do sinal no corte em `Dec2` de `3,20%` para **`1,90%`** e levou a Campeã Precisão a **`0,55 min`** (`INC = 0,47 min` / **28 s**). | Pela lei de Beer-Lambert, a concentração de rede de caseína se relaciona logaritmicamente com a intensidade retroespalhada, linearizando a cauda da subida. |
| **Suavização Causal** | **`LocalLinear 1,0 min`** (p/ Limiar Físico) e **`SMA 0,8` / `RollMed 0,8`** (p/ ML) | `LocalLinear 1,0` + `[0,5–1,5]` levou o **Limiar Físico Puro** ao melhor resultado global (**`1,23 min`** nos 4 protocolos). `RollMed 0,8` zerou influência de micro-bolhas no modo incremental (`0,44 min`). | Média móvel (`SMA`) e `EMA` introduzem atraso de fase de `~win/2` em rampas. A regressão linear local na borda direita zera o atraso de fase, fazendo o limiar disparar no instante real. |
| **Despike Causal** | **`Hampel causal`** (mantido) | Melhor equilíbrio geral. `DiffClip` reduziu misses no alarme seguro (`10,51`), mas distorceu o limiar físico (`3,55 min`). | O Hampel causal remove picos extremos (`209k` em `Nov18/Rodada_5`) sem achatar rampas reais. |
| **Subtração de Fundo (`Dark`) / Cromaticidade** | `dark_subtract` e `chromatic` | `chromatic` obteve o menor CV bruto (`1,22%`), mas reduziu a amplitude relativa e piorou o limiar físico (`3,91 min`). `dark_subtract` não superou `ratio`/`log_ratio`. | Como `R_dark ≈ 1040` já é estável entre `Nov18` e `Dec2`, a razão simples ou `log(S/S_0)` com baseline `[0,5–1,5]` já captura a escala com menor ruído. |

---

## 3. Ranking Final dos Melhores Pipelines de Pré-processamento

Tabelas completas em [preprocessing_ablation_results.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/preprocessing_lab/preprocessing_ablation_results.csv) e [top_combos_base_0.5_1.5.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/preprocessing_lab/top_combos_base_0.5_1.5.csv).

| Pipeline de Pré-processamento | CV `Dec2` | Limiar Físico (MAE 4 prot.) | Precisão `LOO` | Precisão `LODO` | Precisão `INC` | **Precisão Média (3 prot.)** | Alarme Seguro (Pen. 4 prot.) | Transfer `Nov18→Dec2` (Pen.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`00_Baseline_Atual` (`[0,15–0,75]`, `ratio`, `SMA 0,8`)* | *3,20%* | *2,07 min* | *0,75m* | *0,76m* | *0,84m* | *0,78 min* | *23,42 min* | *3,05 min* |
| **`A_Base0.5_1.5_SMA0.8`** (`[0,5–1,5]`, `ratio`, `SMA 0,8`) | 3,11% | 1,52 min | 0,69m | **0,47m (28s)** | 0,53m | **0,56 min (34s)** | **5,07 min** | **2,78 min** |
| **`E_Base0.5_1.5_Log_SMA0.8`** (`[0,5–1,5]`, **`log`**, `SMA 0,8`) | **1,90%** | 1,55 min | **0,66m** | 0,53m | **0,47m (28s)** | **0,55 min (33s)** | 12,74 min | 3,47 min |
| **`D_Base0.5_1.5_LocalLin1.0`** (`[0,5–1,5]`, `ratio`, **`LocalLin 1,0`**) | 3,14% | **1,23 min** | 0,69m | 0,82m | 0,91m | 0,80 min | **7,02 min** | **2,91 min** |
| `05_Base_1.0_3.0` (`[1,0–3,0]`, `ratio`, `SMA 0,8`) | 3,27% | **1,29 min** | 0,69m | 1,03m | 0,52m | 0,75 min | 12,45 min | 3,22 min |

### Gráfico Comparativo dos 25 Pipelines
- [comparacao_25_preprocessamentos_Dec2.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos/comparacao_25_preprocessamentos_Dec2.png)

---

## 4. Recomendação Final de Pré-processamento para Produção

1. **Trocar imediatamente a janela de baseline inicial de `[0,15–0,75]` min para `[0,5–1,5]` min pós-inserção** — é uma mudança física simples, zero custo computacional, que melhora **todos** os algoritmos simultaneamente.
2. **Para o pipeline com ML (`Huber direct_cut`)**: usar **`Hampel causal → SMA 0,8 min → Baseline [0,5–1,5] min → S/S_0`** (melhor equilíbrio geral + **5,07 min** de penalizado e **2,78 min** na transferência `Nov18 → Dec2`) ou **`1 + log(S/S_0)`** se o foco exclusivo for menor MAE pontual (**`0,55 min`** / `0,47 min` no incremental).
3. **Para um algoritmo ultraleve de limiar físico embarcado (sem ML)**: usar **`Hampel causal → LocalLinear 1,0 min → Baseline [0,5–1,5] min → R/R_0`** (`MAE = 1,23 min` nos 4 protocolos, sem atraso de fase).
