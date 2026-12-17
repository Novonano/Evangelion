# Relatório Evangelion — Receita `ReceitaX`

## 1. Decisão Final do Router
- **Vencedor escolhido**: **`M5_Huber_Full_KNN__P1_Ratio`**
- **Origem do vencedor**: **`ROUTER_PADRAO`** *(Router Padrão: `M5_Huber_Full_KNN__P1_Ratio`, score=`3.62`)*
- **Pré-processamento**: `P1_Ratio_SMA` (canal primário: `red`, baseline: `(0.5, 1.5)`, norm: `ratio`, filtro: `sma_0.8`)
- **Modo de objetivo**: `seguro` | **Protocolo de validação**: `LODO+LOO`
- **Superou Relógio Fixo?**: `SIM` | **Navalha de Occam aplicada?**: `NÃO`

## 2. Diagnóstico Automático da Receita
- **Séries válidas**: `8` | **Dias/Lotes**: `2` (2026-11-27, 2026-12-01)
- **Canais disponíveis**: `red, green, blue` → **Primário escolhido**: `red` (ganho médio: `92.4%`, CV no corte: `3.11%`)
- **Cortes anotados (`t_rel`)**: média `27.88 ± 0.93 min` (min `27.00`, max `30.00`)
- **CV da fase lag (`onset`)**: `24.7%` (candidatos `t_onset` ativados: `True`)

### Alertas de Qualidade e Decisão
- Possíveis ensaios outliers detectados: ReceitaX_log16 (usando perda robusta Huber/mediana).
- Baixa dispersão de corte (dp=0.93 min): rigor extra para garantir ganho real sobre o Relógio Fixo.

## 3. Ranking de Candidatos (Estritamente Causal)

| Pos | Origem | Candidato | Score | MAE Alarme (min) | Viés | MAE `-2m` | P90 Erro | `<=1m` | Miss | Penalizado |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `ROUTER_PADRAO` | `M5_Huber_Full_KNN__P1_Ratio` **★** | **3.62** | 1.00 | -0.90 | 0.74 | 1.95 | 55% | 15% | 9.95 |
| 2 | `ROUTER_PADRAO` | `M6_Huber_Onset__P1_Ratio` | **6.47** | 0.70 | -0.31 | 0.63 | 1.09 | 88% | 32% | 20.00 |
| 3 | `ROUTER_PADRAO` | `M3_KNN_Trajetoria__P1_Ratio` | **7.22** | 1.02 | -0.38 | 1.01 | 1.73 | 45% | 35% | 21.70 |
| 4 | `ROUTER_PADRAO` | `M2_Huber_Compact__P1_Ratio` | **7.35** | 0.64 | -0.35 | 0.64 | 1.23 | 88% | 38% | 22.99 |
| 5 | `ROUTER_PADRAO` | `M1_Limiar_Fisico__P3_LocalLin` | **7.78** | 1.15 | -0.06 | 1.31 | 3.30 | 75% | 38% | 23.11 |
| 6 | `ROUTER_PADRAO` | `M2_Huber_Compact__P2_Log` | **9.45** | 0.61 | -0.25 | 0.70 | 1.14 | 88% | 52% | 31.93 |
| 7 | `ROUTER_PADRAO` | `M4_Consenso_Huber_Limiar__P3` | **9.57** | 0.83 | -0.12 | 0.77 | 1.53 | 70% | 60% | 36.48 |
| 8 | `ROUTER_PADRAO` | `M0_Relogio_Fixo__P1` | **9.67** | 0.97 | -0.04 | 0.92 | 1.60 | 50% | 52% | 32.00 |

## 5. Artefatos Salvos
- `recipe_bundle.pkl` — modelo treinado + pré-processamento + calibrador de intervalo pronto para inferência em tempo real
- `diagnostic_summary.json` — diagnóstico e métricas em JSON
- `ranking_candidatos.png` e `series_previsao_vs_anotado.png` — gráficos comparativos