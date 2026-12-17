# Relatório Evangelion — Receita `ReceitaX`

## 1. Decisão Final do Router
- **Vencedor escolhido**: **`GA_huber_comp_dir_a5_rat_s0.5_m25`**
- **Origem do vencedor**: **`GENETICO`** *(Router Padrão: `M2_Huber_Compact__P2_Log`, score=`0.74`)*
- **Pré-processamento**: `GA_ratio_sma_0.5_b0.15_0.75` (canal primário: `red`, baseline: `(0.15, 0.75)`, norm: `ratio`, filtro: `sma_0.5`)
- **Modo de objetivo**: `precisao` | **Protocolo de validação**: `LODO+LOO`
- **Superou Relógio Fixo?**: `SIM` | **Navalha de Occam aplicada?**: `NÃO`

## 2. Diagnóstico Automático da Receita
- **Séries válidas**: `8` | **Dias/Lotes**: `2` (2026-11-27, 2026-12-01)
- **Canais disponíveis**: `red, green, blue` → **Primário escolhido**: `red` (ganho médio: `92.4%`, CV no corte: `3.11%`)
- **Cortes anotados (`t_rel`)**: média `27.88 ± 0.93 min` (min `27.00`, max `30.00`)
- **CV da fase lag (`onset`)**: `24.7%` (candidatos `t_onset` ativados: `True`)

### Alertas de Qualidade e Decisão
- Possíveis ensaios outliers detectados: ReceitaX_log16 (usando perda robusta Huber/mediana).
- Baixa dispersão de corte (dp=0.93 min): rigor extra para garantir ganho real sobre o Relógio Fixo.
- GENÉTICO VENCEU o Router Padrão nas mesmas normas: GA_huber_comp_dir_a5_rat_s0.5_m25 (score=0.55, MAE=0.47m) vs M2_Huber_Compact__P2_Log (score=0.74, MAE=0.61m).

## 3. Ranking de Candidatos (Estritamente Causal)

| Pos | Origem | Candidato | Score | MAE Alarme (min) | Viés | MAE `-2m` | P90 Erro | `<=1m` | Miss | Penalizado |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `GENETICO` | `GA_huber_comp_dir_a5_rat_s0.5_m25` **★** | **0.55** | 0.47 | -0.22 | 0.41 | 0.95 | 82% | 30% | 18.34 |
| 2 | `GENETICO` | `GA_huber_comp_dir_a5_rat_s0.8_m25` | **0.55** | 0.49 | -0.19 | 0.39 | 0.95 | 82% | 42% | 25.84 |
| 3 | `GENETICO` | `GA_huber_comp_dir_a10_rat_s1.2_m25` | **0.56** | 0.48 | -0.18 | 0.41 | 0.99 | 82% | 40% | 24.33 |
| 4 | `GENETICO` | `GA_huber_comp_dir_a10_rat_s0.5_m25` | **0.57** | 0.50 | -0.16 | 0.42 | 0.95 | 82% | 48% | 28.83 |
| 5 | `GENETICO` | `GA_huber_comp_dir_a5_rat_s1.2_m25` | **0.57** | 0.49 | -0.29 | 0.42 | 0.99 | 82% | 22% | 13.89 |
| 6 | `ROUTER_PADRAO` | `M2_Huber_Compact__P2_Log` | **0.74** | 0.61 | -0.25 | 0.70 | 1.14 | 88% | 52% | 31.93 |
| 7 | `ROUTER_PADRAO` | `M6_Huber_Onset__P1_Ratio` | **0.75** | 0.70 | -0.31 | 0.63 | 1.09 | 88% | 32% | 20.00 |
| 8 | `ROUTER_PADRAO` | `M2_Huber_Compact__P1_Ratio` | **0.76** | 0.64 | -0.35 | 0.64 | 1.23 | 88% | 38% | 22.99 |
| 9 | `ROUTER_PADRAO` | `M4_Consenso_Huber_Limiar__P3` | **0.96** | 0.83 | -0.12 | 0.77 | 1.53 | 70% | 60% | 36.48 |
| 10 | `ROUTER_PADRAO` | `M0_Relogio_Fixo__P1` | **1.08** | 0.97 | -0.04 | 0.92 | 1.60 | 50% | 52% | 32.00 |
| 11 | `ROUTER_PADRAO` | `M5_Huber_Full_KNN__P1_Ratio` | **1.11** | 1.00 | -0.90 | 0.74 | 1.95 | 55% | 15% | 9.95 |
| 12 | `ROUTER_PADRAO` | `M3_KNN_Trajetoria__P1_Ratio` | **1.16** | 1.02 | -0.38 | 1.01 | 1.73 | 45% | 35% | 21.70 |
| 13 | `ROUTER_PADRAO` | `M1_Limiar_Fisico__P3_LocalLin` | **1.63** | 1.15 | -0.06 | 1.31 | 3.30 | 75% | 38% | 23.11 |

## 4. Resumo da Busca Genética
- **População**: `48` | **Gerações rodadas**: `25` | **Genomas únicos avaliados**: `1048` | **Tempo**: `273.3 s`
- **Melhor Genético validado**: `GA_huber_comp_dir_a5_rat_s0.5_m25` (score=`0.55`, MAE=`0.47m`)
- **Melhor Router Padrão**: `M2_Huber_Compact__P2_Log` (score=`0.74`)
- **Decisão final nas mesmas normas**: **`GENETICO`** (`GA_huber_comp_dir_a5_rat_s0.5_m25`)
- Arquivos extras: `best_genome.json`, `genetic_history.csv`, `top_genomes.csv`, `evolucao_genetica.png`

## 5. Artefatos Salvos
- `recipe_bundle.pkl` — modelo treinado + pré-processamento + calibrador de intervalo pronto para inferência em tempo real
- `diagnostic_summary.json` — diagnóstico e métricas em JSON
- `ranking_candidatos.png` e `series_previsao_vs_anotado.png` — gráficos comparativos