# Relatório Evangelion — Receita `ReceitaX`

## 1. Decisão Final do Router
- **Vencedor escolhido**: **`M2_Huber_Compact__P2_Log`**
- **Pré-processamento**: `P2_Log_SMA` (canal primário: `red`, baseline: `(0.5, 1.5)`, norm: `log_ratio`, filtro: `sma_0.8`)
- **Modo de objetivo**: `precisao` | **Protocolo de validação**: `LODO+LOO`
- **Superou Relógio Fixo?**: `SIM` | **Navalha de Occam aplicada?**: `NÃO`

## 2. Diagnóstico Automático da Receita
- **Séries válidas**: `8` | **Dias/Lotes**: `2` (2026-11-27, 2026-12-01)
- **Canais disponíveis**: `red, green, blue` → **Primário escolhido**: `red` (ganho médio: `92.4%`, CV no corte: `3.11%`)
- **Cortes anotados (`t_rel`)**: média `27.88 ± 0.93 min` (min `27.00`, max `30.00`)
- **CV da fase lag (`onset`)**: `24.6%` (candidatos `t_onset` ativados: `True`)

### Alertas de Qualidade e Decisão
- Possíveis ensaios outliers detectados: log16 (usando perda robusta Huber/mediana).
- Baixa dispersão de corte (dp=0.93 min): rigor extra para garantir ganho real sobre o Relógio Fixo.

## 3. Ranking de Candidatos (Estritamente Causal)

| Pos | Candidato | Score | MAE Alarme (min) | Viés | MAE `-2m` | P90 Erro | `<=1m` | Miss | Penalizado |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `M2_Huber_Compact__P2_Log` **★** | **0.75** | 0.62 | -0.27 | 0.69 | 1.14 | 88% | 52% | 31.94 |
| 2 | `M6_Huber_Onset__P1_Ratio` | **0.75** | 0.70 | -0.31 | 0.63 | 1.09 | 88% | 32% | 20.00 |
| 3 | `M2_Huber_Compact__P1_Ratio` | **0.76** | 0.64 | -0.37 | 0.64 | 1.23 | 88% | 30% | 18.50 |
| 4 | `M4_Consenso_Huber_Limiar__P3` | **0.92** | 0.81 | -0.14 | 0.76 | 1.44 | 78% | 60% | 36.48 |
| 5 | `M0_Relogio_Fixo__P1` | **1.08** | 0.97 | -0.04 | 0.92 | 1.60 | 50% | 52% | 32.00 |
| 6 | `M5_Huber_Full_KNN__P1_Ratio` | **1.12** | 1.02 | -0.92 | 0.74 | 1.95 | 55% | 15% | 9.97 |
| 7 | `M3_KNN_Trajetoria__P1_Ratio` | **1.16** | 1.02 | -0.38 | 1.01 | 1.73 | 45% | 35% | 21.70 |
| 8 | `M1_Limiar_Fisico__P3_LocalLin` | **1.63** | 1.15 | -0.06 | 1.31 | 3.30 | 75% | 38% | 23.11 |

## 4. Artefatos Salvos
- `recipe_bundle.pkl` — modelo treinado + pré-processamento + calibrador de intervalo pronto para inferência em tempo real
- `diagnostic_summary.json` — diagnóstico e métricas em JSON
- `ranking_candidatos.png` e `series_previsao_vs_anotado.png` — gráficos comparativos