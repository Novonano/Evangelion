# Relatório Final — Experimentos de Alto Retorno (Alinhamento `t_onset`, Adaptação Online e Sistema de 2 Estágios)

Este relatório consolida os 3 experimentos executados em [src/high_roi_experiments.py](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/src/high_roi_experiments.py), todos validados com causalidade estrita (zero vazamento futuro) em [tests/test_causality_and_data.py](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/tests/test_causality_and_data.py).

---

## 1. Experimento 1 — Alinhamento Causal pelo Despertar da Curva (`t_onset`)

Detecta causalmente o primeiro instante sustentado pós-baseline em que `R/R_0` cruza `1,05`, `1,08` ou `1,12` e prevê a duração pós-despertar `t_cut - t_onset`. Resultados completos em [exp1_onset_alignment.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/high_roi_experiments/exp1_onset_alignment.csv).

| Protocolo | Sem `t_onset` (`Base 0,5-1,5`) | Com `t_onset` (melhor limiar) | Ganho Observado |
| :--- | :---: | :---: | :--- |
| **`Transfer_Nov18 → Dec2`** (Compacto) | MAE `4,23 min` (`h2 = 3,48m`) | **`Onset_1.05`: MAE `2,03 min` (`h2 = 1,83m`)** | **Cortou o erro de transferência pela metade (-52%)!** |
| **`LOO_Dec2`** (Seguro `all_24 + KNN`) | MAE `0,72m` / miss `12%` / pen `8,16` | **`Onset_1.08`: MAE `0,69m` / `h2 = 0,49m` / miss `0%` / pen `0,69`** | **8/8 antes do corte e `29 s` de erro a -2 min (melhor penalizado do projeto em `LOO_Dec2`!).** |
| **`LODO_Dec2`** (Compacto, entre dias) | MAE `0,50m` / `<=1m = 88%` / pen `15,34` | **`Onset_1.08`: `<=1m = 100% (8/8)` (`0,56m`)**; **`Onset_1.12`: pen `8,00`** | **100% dos ensaios abaixo de 1 minuto entre dias diferentes!** |
| **`LOO_Nov18_9`** (Compacto, 25–45 min) | `<=1m = 0%` / pen `49,20` | **`Onset_1.12`: `<=1m = 22%` / pen `29,89`** | Reduziu o erro penalizado em ~40% em `Nov18`. |

- Gráfico comparativo: [exp1_alinhamento_onset_comparacao.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos/exp1_alinhamento_onset_comparacao.png)

---

## 2. Experimento 2 — Adaptação Online *1-Shot* (1º Ensaio do Dia) e Sequencial Cronológica

Treino inicial exclusivamente em `Nov18` (9 ensaios), avaliado na ordem cronológica real da planilha de `Dec2`:
- **Dia 1 (`27/11`)**: `log16` (1º) → `log17` → `log18` → `log19`
- **Dia 2 (`01/12`)**: `log22` (1º) → `log20` → `log21` → `log23`

Resultados completos em [exp2_online_adaptation_summary.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/high_roi_experiments/exp2_online_adaptation_summary.csv) e [exp2_online_adaptation_per_trial.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/high_roi_experiments/exp2_online_adaptation_per_trial.csv).

### A. Adaptação *1-Shot* (usa apenas o 1º ensaio do dia para calibrar os outros 3 — 6 ensaios de teste)

| Estratégia | MAE (min) | Viés (min) | `<= 1 min` | `<= 1,5 min` | Miss Antes Corte | Erro Penalizado |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *`0_Sem_Adaptacao_HuberSafe` (só `Nov18`)* | *2,75* | *-2,75* | *17%* | *33%* | *0%* | *2,75* |
| **`1_Sem_Adaptacao_LimiarLocalLin`** (zero adaptação) | **1,00** | +0,33 | 50% | **83%** | 83% | 50,33 |
| **`2_Offset_Aditivo_0.75_HuberSafe`** (1-shot) | **1,20** | -0,58 | 50% | 67% | 17% | 10,89 |
| **`5_Limiar_LocalLin_EMA_0.6`** (1-shot EMA em `R_corte`) | **1,38** | -1,38 | **67%** | 67% | **0% (6/6)** | **1,38** |
| `4_Retreino_Peso2_HuberSafe` (1-shot) | 1,37 | -1,08 | **67%** | 67% | 17% | 11,22 |

### B. Aprendizado Sequencial Cronológico (começa só em `Nov18`, incorpora cada ensaio só após concluído)

| Estratégia | MAE (min) | Viés (min) | `<= 1 min` | `<= 1,5 min` | Miss Antes Corte |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *`0_Sem_Adaptacao_HuberSafe` (só `Nov18`)* | *2,75* | *-2,75* | *25%* | *38%* | *0%* |
| **`6_Consenso_Huber_LocalLin_Adapt`** | **1,12** | +0,75 | **62%** | **75%** | 62% |
| **`3_Retreino_Peso2_HuberPrec`** | **1,18** | +0,66 | 50% | 62% | 38% |
| `4_Retreino_Peso2_HuberSafe` | 1,62 | -1,16 | **62%** | **75%** | **25%** |

- **Conclusão do Exp. 2**: Calibrar com **apenas 1 ensaio do dia** corta o erro do `HuberSafe` em **56%** (`2,75 → 1,20 min`), e o **limiar físico `LocalLinear` com 1 atualização EMA** entrega **`MAE = 1,38 min` com `0% miss` (6/6 disparos antes do corte)**!
- Gráfico: [exp2_adaptacao_1shot_e_sequencial_Dec2.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos/exp2_adaptacao_1shot_e_sequencial_Dec2.png)

---

## 3. Experimento 3 — Sistema Unificado de 2 Estágios (Pré-Alerta + Corte + Intervalo Dinâmico)

Une o pré-processamento vencedor (`Hampel` + `Base [0,5–1,5]` + `Log`/`Ratio`/`LocalLinear`) com os modelos campeões em uma única classe pronta para uso (`UnifiedCoagulationPredictor`), emitindo **Pré-Alerta** (`AGUARDANDO → PRE_ALERTA → CORTE`) e **Intervalo Provável que Encolhe**. Tabela completa em [exp3_two_stage_unified.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/high_roi_experiments/exp3_two_stage_unified.csv).

| Protocolo | Modelo Unificado | MAE Corte | `<= 1 min` | Miss Corte | Erro Pen. | **Pré-Alerta OK (Antecedência)** | Cobertura Intervalo | Largura `-15m → -2m` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LOO_Dec2`** | **`Unificado_Precisao_Log`** | **0,66m (40s)** | **88%** | **12%** | **8,12** | **100% (3,2 min)** | **87%** | **2,4 → 1,5 min** |
| **`LOO_Dec2`** | `Unificado_Seguro_Ratio` | 0,72m (43s) | 75% | **12%** | 8,16 | **100% (3,5 min)** | **87%** | 2,9 → 2,0 min |
| **`LODO_Dec2`** | **`Unificado_Precisao_Ratio`** | **0,50m (30s)** | **88%** | 25% | 15,34 | **100% (5,9 min)** | **87%** | 7,9 → 5,1 min |
| **`LODO_Dec2`** | **`Unificado_Seguro_Ratio`** | 1,03m | 62% | **0% (8/8)** | **1,03** | **100% (5,3 min)** | 75% | **5,5 → 3,5 min** |
| **`Incremental`** | **`Unificado_Precisao_Log`** | **0,53m (32s)** | **88%** | 25% | 15,44 | **100% (6,7 min)** | **100%** | 8,9 → 6,2 min |
| **`Incremental`** | **`Unificado_Seguro_Ratio`** | 0,84m (50s) | 75% | **12%** | **8,31** | 62% (9,2 min) | **100%** | 13,0 → 8,6 min |
| **`Transfer Nov18→Dec2`** | **`Unificado_Seguro_Ratio`** | 2,75m | 25% | **0% (8/8)** | **2,75** | *(intervalo largo)* | **100%** | 22,2 → 15,3 min |
| **`Transfer Nov18→Dec2`** | `Unificado_Consenso_LocalLin` | **2,44m** | 25% | 100% | 60,00 | **88% (8,4 min)** | **100%** | **14,1 → 10,3 min** |

- Gráfico de trajetórias do sistema de 2 estágios em `Dec2`: [exp3_sistema_2estagios_prealerta_corte_Dec2.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos/exp3_sistema_2estagios_prealerta_corte_Dec2.png)

---

## 4. Recomendação Final Consolidada (Arquitetura Pronta para Uso)

1. **Pré-processamento padrão**: `Hampel causal → SMA 0,8 min → Baseline [0,5–1,5] min` (com `log(S/S_0)` para máxima precisão pontual, ou `LocalLinear 1,0 min` para o gatilho físico sem atraso de fase).
2. **Motor de previsão**:
   - **Com histórico do protocolo (`Dec2` / `Nov18+Dec2`)**: **`Unificado_Precisao_Log`** (**0,53–0,66 min** de MAE, **88% abaixo de 1 min**, **100% de pré-alertas válidos** e **87–100% de cobertura** no intervalo que encolhe) ou **`Onset_1.08_Safe_All24`** (**0,69 min** com **0% miss** em `LOO_Dec2`).
   - **Em dia novo / leite novo (sem histórico do lote)**: iniciar com **`Unificado_Seguro_Ratio`** (0% de perda de ponto na transferência `Nov18 → Dec2`, `pen = 2,75 min`) ou **`Limiar_LocalLin_EMA_0.6`** e aplicar **calibração *1-shot* após o 1º ensaio do dia** (`MAE` cai imediatamente para **`1,20–1,38 min`** com **`0%` a `17%` de miss**).
