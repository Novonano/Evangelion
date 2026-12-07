# Relatório Evangelion — Receita `Sep9`

## 1. Decisão Final do Router
- **Vencedor escolhido**: **`M2_Huber_Compact__P1_Ratio`**
- **Pré-processamento**: `P1_Ratio_SMA` (canal primário: `blue`, baseline: `(0.5, 1.5)`, norm: `ratio`, filtro: `sma_0.8`)
- **Modo de objetivo**: `precisao` | **Protocolo de validação**: `LOO`
- **Superou Relógio Fixo?**: `SIM` | **Navalha de Occam aplicada?**: `SIM`

## 2. Diagnóstico Automático da Receita
- **Séries válidas**: `15` | **Dias/Lotes**: `0` (não informado)
- **Canais disponíveis**: `blue` → **Primário escolhido**: `blue` (ganho médio: `11.5%`, CV no corte: `1.29%`)
- **Cortes anotados (`t_rel`)**: média `27.95 ± 3.10 min` (min `19.53`, max `30.99`)
- **CV da fase lag (`onset`)**: `34.2%` (candidatos `t_onset` ativados: `True`)

### Alertas de Qualidade e Decisão
- Sem identificação de múltiplos dias/lotes: validação via LOO (validar depois em dia novo).
- Navalha de Occam aplicada: M2_Huber_Compact__P1_Ratio empatou tecnicamente (<= 0.15m) com M4_Consenso_Huber_Limiar__P3 e foi escolhido por ser mais simples.

## 3. Ranking de Candidatos (Estritamente Causal)

| Pos | Candidato | Score | MAE Alarme (min) | Viés | MAE `-2m` | P90 Erro | `<=1m` | Miss | Penalizado |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `M4_Consenso_Huber_Limiar__P3` | **2.41** | 2.24 | +0.90 | 1.78 | 3.78 | 27% | 73% | 44.67 |
| 2 | `M2_Huber_Compact__P1_Ratio` **★** | **2.51** | 2.29 | +0.65 | 2.03 | 3.78 | 27% | 67% | 40.82 |
| 3 | `M0_Relogio_Fixo__P1` | **2.73** | 2.44 | +0.80 | 2.66 | 3.55 | 20% | 53% | 32.82 |
| 4 | `M5_Huber_Full_KNN__P1_Ratio` | **2.75** | 2.51 | +0.67 | 2.08 | 4.38 | 27% | 67% | 40.92 |
| 5 | `M6_Huber_Onset__P1_Ratio` | **2.84** | 2.36 | +0.49 | 2.09 | 5.18 | 33% | 60% | 36.94 |
| 6 | `M3_KNN_Trajetoria__P1_Ratio` | **3.76** | 3.45 | +0.48 | 3.45 | 4.97 | 0% | 53% | 33.49 |
| 7 | `M1_Limiar_Fisico__P3_LocalLin` | **5.18** | 5.25 | -1.37 | 2.78 | 8.58 | 13% | 60% | 39.31 |

## 4. Artefatos Salvos
- `recipe_bundle.pkl` — modelo treinado + pré-processamento + calibrador de intervalo pronto para inferência em tempo real
- `diagnostic_summary.json` — diagnóstico e métricas em JSON
- `ranking_candidatos.png` e `series_previsao_vs_anotado.png` — gráficos comparativos