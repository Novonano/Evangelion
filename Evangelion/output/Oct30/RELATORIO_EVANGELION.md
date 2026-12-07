# Relatório Evangelion — Receita `Oct30`

## 1. Decisão Final do Router
- **Vencedor escolhido**: **`M4_Consenso_Huber_Limiar__P3`**
- **Pré-processamento**: `P3_Ratio_LocalLin` (canal primário: `red`, baseline: `(0.5, 1.5)`, norm: `ratio`, filtro: `local_linear_1.0`)
- **Modo de objetivo**: `precisao` | **Protocolo de validação**: `LOO`
- **Superou Relógio Fixo?**: `SIM` | **Navalha de Occam aplicada?**: `NÃO`

## 2. Diagnóstico Automático da Receita
- **Séries válidas**: `8` | **Dias/Lotes**: `0` (não informado)
- **Canais disponíveis**: `red, green, blue` → **Primário escolhido**: `red` (ganho médio: `12.3%`, CV no corte: `1.16%`)
- **Cortes anotados (`t_rel`)**: média `18.14 ± 3.35 min` (min `13.92`, max `25.51`)
- **CV da fase lag (`onset`)**: `40.5%` (candidatos `t_onset` ativados: `True`)

### Alertas de Qualidade e Decisão
- Anotação de corte em minutos inteiros (resolução mínima de ±0,5 min).
- Sem identificação de múltiplos dias/lotes: validação via LOO (validar depois em dia novo).

## 3. Ranking de Candidatos (Estritamente Causal)

| Pos | Candidato | Score | MAE Alarme (min) | Viés | MAE `-2m` | P90 Erro | `<=1m` | Miss | Penalizado |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `M4_Consenso_Huber_Limiar__P3` **★** | **2.80** | 2.60 | +0.37 | 2.03 | 4.45 | 25% | 75% | 46.12 |
| 2 | `M5_Huber_Full_KNN__P1_Ratio` | **2.86** | 2.53 | -0.13 | 2.37 | 4.43 | 38% | 62% | 38.83 |
| 3 | `M6_Huber_Onset__P1_Ratio` | **3.36** | 2.60 | +0.86 | 2.78 | 6.14 | 38% | 75% | 45.87 |
| 4 | `M0_Relogio_Fixo__P1` | **3.41** | 2.96 | -0.94 | 2.93 | 5.25 | 12% | 50% | 31.95 |
| 5 | `M2_Huber_Compact__P2_Log` | **3.45** | 3.16 | -0.19 | 2.74 | 5.23 | 0% | 62% | 39.18 |
| 6 | `M2_Huber_Compact__P1_Ratio` | **3.54** | 3.19 | -0.09 | 2.76 | 5.60 | 0% | 62% | 39.14 |
| 7 | `M3_KNN_Trajetoria__P1_Ratio` | **3.73** | 3.13 | -0.41 | 2.62 | 6.90 | 50% | 62% | 39.27 |
| 8 | `M1_Limiar_Fisico__P3_LocalLin` | **4.84** | 4.73 | -3.66 | 1.57 | 10.03 | 12% | 38% | 26.70 |

## 4. Artefatos Salvos
- `recipe_bundle.pkl` — modelo treinado + pré-processamento + calibrador de intervalo pronto para inferência em tempo real
- `diagnostic_summary.json` — diagnóstico e métricas em JSON
- `ranking_candidatos.png` e `series_previsao_vs_anotado.png` — gráficos comparativos