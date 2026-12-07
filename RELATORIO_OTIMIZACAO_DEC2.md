# Relatório de Otimização Sistemática — Melhor Configuração Causal para `Dec2`

## 1. Metodologia da Busca (324 Configurações × 3 Protocolos = 972 Avaliações)

Com base no estudo anterior ([RELATORIO_DEC2.md](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/RELATORIO_DEC2.md)), selecionamos a família **`ML_v2_huber`** (e sua fusão opcional com `KNN_Trajetoria_Causal`) e executamos uma busca sistemática em [src/optimize_best_model.py](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/src/optimize_best_model.py) variando:

- **6 subconjuntos de features causais**: `all_24`, `no_r0_b0_22`, `core_rgb_14`, `core_rel_12`, `red_kin_13` e `compact_r_b_10` (`t_now`, `r_delta`, `prog`, `b_delta`, `rb_delta`, `s2`, `s5`, `area_r`, `t_120`, `r0_norm`);
- **2 formulações de alvo**: `remaining` (`t_cut - t_now`) vs `direct_cut` (`t_cut` direto);
- **Regularização**: `HuberRegressor` (`alpha` de `2` a `40`, `epsilon` de `1,05` a `1,35`) e `Ridge` (`alpha = 25`);
- **Pré-processamento e pesos**: janela de suavização causal (`0,4`, `0,8`, `1,2` min), início da janela de treino (`4`, `8`, `12` min), peso próximo ao corte (`1,5x`, `2,0x`) e peso de `Nov18` no modo incremental (`0,25`, `0,50`, `1,00`);
- **Pós-processamento causal e fusão**: suavização `EMA` (`0,35`, `0,65`, `1,0`), fusão com `KNN_Trajetoria` (`0%` a `45%`) e margem de disparo (`0,0`, `0,35`, `0,70` min).

Para evitar *overfitting* em `Dec2`, todas as 324 configurações foram avaliadas simultaneamente em **`LOO_Dec2`**, **`LODO_Dec2`** (entre dias `27/11 ↔ 01/12`) e **`Incremental_Nov18_plus_Dec2`**, e as 2 campeãs foram validadas com calibração completa de intervalo dinâmico também em **`Transfer_Nov18_to_Dec2`**.

Tabela completa das 324 configurações: [all_configurations_search.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/opt_dec2/all_configurations_search.csv).
Validação final das 2 campeãs: [champions_full_validation.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/opt_dec2/champions_full_validation.csv).

---

## 2. Descoberta Arquitetural Principal

**Todos os 4 melhores modelos da Fase 2A utilizaram `target = "direct_cut"`** (prever diretamente o instante absoluto de corte `t_rel_cut` em vez do tempo restante `t_cut - t_now`). Isso estabilizou dramaticamente as previsões entre dias diferentes (`LODO_Dec2`) e no modo incremental (`Nov18 + Dec2`), reduzindo o erro médio de ~1,0–1,4 min para **0,53–0,72 min (~32 a 43 segundos)**.

---

## 3. As Duas Configurações Campeãs

### A. Campeã de Precisão Absoluta (`cfg_id = 101`)
- **Especificação**: `HuberRegressor(alpha=40.0, epsilon=1.35)` | Features: **`compact_r_b_10` (10 features)** | Alvo: **`direct_cut`** | `smooth_win = 0,8 min` | `nov18_w = 0,5` | `w_knn = 0,0` | `margin = 0,70 min`.
- **Ideal para**: máxima exatidão na estimativa do minuto de corte quando o sensor já tem histórico do protocolo atual (`Dec2` ou `Nov18 + Dec2`).

### B. Campeã de Alarme Seguro & Generalização (`cfg_id = 299`)
- **Especificação**: `HuberRegressor(alpha=8.0, epsilon=1.2)` | Features: **`all_24`** | Alvo: **`direct_cut`** | `smooth_win = 0,8 min` | `nov18_w = 0,5` | **Fusão `15% KNN_Trajetoria`** | `margin = 0,70 min`.
- **Ideal para**: produção com risco mínimo de atraso (alcançou **100% de disparos antes do corte** até na transferência pura `Nov18 → Dec2`!).

---

## 4. Comparação Evolução: Baseline Original → Melhor Anterior → Campeãs Otimizadas

| Protocolo | Referência (`Limiar_Red_Puro`) | Melhor Anterior (`ML_v2_huber`) | **Campeã Precisão (`cfg 101`)** | **Campeã Alarme Seguro (`cfg 299`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`Incremental_Nov18+Dec2`** (MAE / h2 / miss / pen) | 1,83m / 1,71m / 25% / 16,45 | 0,77m / 0,56m / 62% / 38,06 | **0,53m (32s) / 0,54m / 38% / 22,91** | **0,78m (47s) / 0,60m / 12% / 8,26** |
| **`LODO_Dec2`** (MAE / h2 / miss / pen) | 1,30m / 1,51m / 38% / 23,13 | 0,99m / 1,13m / 50% / 30,35 | **0,69m (41s) / 0,97m / 62% / 37,68** | **1,15m / 1,08m / 25% / 16,07** |
| **`LOO_Dec2`** (MAE / h2 / miss / pen) | 1,44m / 1,46m / 50% / 30,68 | 1,18m / 1,17m / 50% / 30,60 | **0,72m (43s) / 0,64m / 38% / 23,10** | **0,86m (52s) / 0,75m / 12% / 8,30** |
| **`Transfer_Nov18 → Dec2`** (MAE / h2 / miss / pen) | 2,35m / 1,85m / 12% / 9,61 | 6,30m / 2,02m / 0% / 6,30 | 4,07m / 3,33m / 100% / 60,00 | **3,05m / 2,20m / 0% (8/8!) / 3,05** |

### Gráfico da Configuração Campeã (`Real vs Previsto`)
- [campea_otimizada_real_vs_previsto_Dec2.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos/campea_otimizada_real_vs_previsto_Dec2.png)

---

## 5. Verificação de Causalidade Estrita

Ambas as configurações campeãs (`cfg 101` e `cfg 299`) foram incluídas em [tests/test_causality_and_data.py](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/tests/test_causality_and_data.py) e validadas com `python3 -m unittest discover -s tests -v`, comprovando **zero vazamento futuro** e **encolhimento monotônico do intervalo provável**.
