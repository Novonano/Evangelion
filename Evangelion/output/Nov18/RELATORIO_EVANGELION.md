# Relatório Evangelion — Receita `Nov18`

## 1. Decisão Final do Router
- **Vencedor escolhido**: **`M4_Consenso_Huber_Limiar__P3`**
- **Pré-processamento**: `P3_Ratio_LocalLin` (canal primário: `red`, baseline: `(0.5, 1.5)`, norm: `ratio`, filtro: `local_linear_1.0`)
- **Modo de objetivo**: `precisao` | **Protocolo de validação**: `LOO`
- **Superou Relógio Fixo?**: `NÃO (atenção!)` | **Navalha de Occam aplicada?**: `NÃO`

## 2. Diagnóstico Automático da Receita
- **Séries válidas**: `9` | **Dias/Lotes**: `0` (não informado)
- **Canais disponíveis**: `red, green, blue` → **Primário escolhido**: `red` (ganho médio: `79.4%`, CV no corte: `7.10%`)
- **Cortes anotados (`t_rel`)**: média `29.91 ± 5.75 min` (min `23.56`, max `42.98`)
- **CV da fase lag (`onset`)**: `37.9%` (candidatos `t_onset` ativados: `True`)

### Alertas de Qualidade e Decisão
- Anotação de corte parece quantizada de 5 em 5 min (ruído mínimo inevitável de ±2,5 min).
- Sem identificação de múltiplos dias/lotes: validação via LOO (validar depois em dia novo).
- ALERTA: Melhor modelo sensorial (M4_Consenso_Huber_Limiar__P3, score=5.13) não superou o Relógio Fixo (score=4.71). Verificar sinal do sensor ou variabilidade da anotação.

## 3. Ranking de Candidatos (Estritamente Causal)

| Pos | Candidato | Score | MAE Alarme (min) | Viés | MAE `-2m` | P90 Erro | `<=1m` | Miss | Penalizado |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `M0_Relogio_Fixo__P1` | **4.71** | 4.01 | -0.10 | 3.96 | 7.60 | 44% | 67% | 41.50 |
| 2 | `M4_Consenso_Huber_Limiar__P3` **★** | **5.13** | 4.58 | +0.70 | 4.37 | 7.64 | 22% | 89% | 54.75 |
| 3 | `M3_KNN_Trajetoria__P1_Ratio` | **5.51** | 4.36 | -2.70 | 4.33 | 10.19 | 0% | 56% | 35.83 |
| 4 | `M5_Huber_Full_KNN__P1_Ratio` | **5.81** | 4.55 | -0.64 | 4.45 | 11.01 | 22% | 56% | 35.44 |
| 5 | `M1_Limiar_Fisico__P3_LocalLin` | **6.00** | 5.23 | -2.40 | 3.83 | 11.16 | 11% | 67% | 42.30 |
| 6 | `M2_Huber_Compact__P1_Ratio` | **7.52** | 6.39 | +0.28 | 6.15 | 12.37 | 22% | 78% | 48.44 |
| 7 | `M2_Huber_Compact__P2_Log` | **7.53** | 6.44 | +0.47 | 6.26 | 12.18 | 22% | 78% | 48.39 |
| 8 | `M6_Huber_Onset__P1_Ratio` | **9.67** | 8.04 | -0.53 | 7.48 | 17.02 | 11% | 56% | 37.62 |

## 4. Artefatos Salvos
- `recipe_bundle.pkl` — modelo treinado + pré-processamento + calibrador de intervalo pronto para inferência em tempo real
- `diagnostic_summary.json` — diagnóstico e métricas em JSON
- `ranking_candidatos.png` e `series_previsao_vs_anotado.png` — gráficos comparativos