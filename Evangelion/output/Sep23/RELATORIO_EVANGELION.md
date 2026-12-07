# Relatório Evangelion — Receita `Sep23`

## 1. Decisão Final do Router
- **Vencedor escolhido**: **`M3_KNN_Trajetoria__P1_Ratio`**
- **Pré-processamento**: `P1_Ratio_SMA` (canal primário: `blue`, baseline: `(0.5, 1.5)`, norm: `ratio`, filtro: `sma_0.8`)
- **Modo de objetivo**: `precisao` | **Protocolo de validação**: `LOO`
- **Superou Relógio Fixo?**: `SIM` | **Navalha de Occam aplicada?**: `NÃO`

## 2. Diagnóstico Automático da Receita
- **Séries válidas**: `6` | **Dias/Lotes**: `0` (não informado)
- **Canais disponíveis**: `blue` → **Primário escolhido**: `blue` (ganho médio: `2.7%`, CV no corte: `1.72%`)
- **Cortes anotados (`t_rel`)**: média `29.44 ± 2.47 min` (min `26.15`, max `32.98`)
- **CV da fase lag (`onset`)**: `20.9%` (candidatos `t_onset` ativados: `False`)

### Alertas de Qualidade e Decisão
- Sem identificação de múltiplos dias/lotes: validação via LOO (validar depois em dia novo).

## 3. Ranking de Candidatos (Estritamente Causal)

| Pos | Candidato | Score | MAE Alarme (min) | Viés | MAE `-2m` | P90 Erro | `<=1m` | Miss | Penalizado |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `M3_KNN_Trajetoria__P1_Ratio` **★** | **3.06** | 2.61 | -1.02 | 2.48 | 5.05 | 50% | 33% | 21.81 |
| 2 | `M4_Consenso_Huber_Limiar__P3` | **3.34** | 3.12 | +0.01 | 2.83 | 4.67 | 17% | 67% | 41.56 |
| 3 | `M2_Huber_Compact__P1_Ratio` | **3.42** | 3.09 | -0.11 | 3.05 | 4.80 | 17% | 67% | 41.60 |
| 4 | `M0_Relogio_Fixo__P1` | **3.64** | 3.41 | -0.23 | 3.48 | 4.46 | 0% | 50% | 31.82 |
| 5 | `M1_Limiar_Fisico__P3_LocalLin` | **13.41** | 15.52 | -15.52 | 4.33 | 21.78 | 0% | 0% | 15.52 |

## 4. Artefatos Salvos
- `recipe_bundle.pkl` — modelo treinado + pré-processamento + calibrador de intervalo pronto para inferência em tempo real
- `diagnostic_summary.json` — diagnóstico e métricas em JSON
- `ranking_candidatos.png` e `series_previsao_vs_anotado.png` — gráficos comparativos