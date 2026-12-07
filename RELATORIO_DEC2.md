# Relatório Focado — Otimização Causal da Previsão de Corte em `Dec2`

## 1. Objetivo e Protocolo

Avaliar exaustivamente **15 algoritmos estritamente causais** (físicos, ópticos multi-canal, sigmoidais online, regressões regularizadas, árvores, KNN de trajetória e ensembles) sobre os 8 ensaios de [`Dados/Dec2`](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/Dados/Dec2) (`log16` a `log23`), buscando reduzir ao máximo a distância temporal entre o corte previsto e o corte visual anotado, **sem nenhum vazamento futuro**.

Para evitar otimismo artificial (já que `Dec2` tem desvio padrão de apenas `0,99 min`), todos os modelos foram testados em **4 protocolos complementares**:
1. **`LOO_Dec2`**: Leave-One-Trial-Out nos 8 ensaios de `Dec2` (comparável diretamente ao `1,39 min` da planilha original).
2. **`LODO_Dec2`**: Leave-One-Day-Out (`27/11` `log16–19` → `01/12` `log20–23` e vice-versa), testando generalização entre dias/lotes.
3. **`Incremental_Nov18_plus_Dec2`**: treino em `Nov18` (9 rodadas) + 7 ensaios de `Dec2`, teste no 1 restante de `Dec2` (simula o sensor aprendendo continuamente ao acumular novos dias).
4. **`Transfer_Nov18_to_Dec2`**: treino exclusivo em `Nov18` (9 rodadas), teste em `Dec2` com **zero rótulos de `Dec2`** no treino.

---

## 2. Diagnóstico Fino dos 8 Ensaios de `Dec2`

- **Dois dias distintos**:
  - `27/11` (`log16`–`log19`): corte visual `28, 28, 28, 30 min` (média `28,5 min`), `R0` mais alto (`6.338–6.692`), `G_cut ≈ 1,23`.
  - `01/12` (`log20`–`log23`): corte visual `27, 28, 27, 27 min` (média `27,25 min`), `R0` mais baixo (`6.252–6.385`), `G_cut ≈ 1,09`.
- **Correlações descobertas**: `R0` inicial tem correlação **`+0,768`** com o tempo de corte visual; `t_105` (início da subida de `Red`) tem correlação **`+0,618`**.
- **Por que o limiar simples de `R/R0` errava `log16` e `log19`**:
  - `log16` teve a subida óptica deslocada ~3–4 min mais tarde (`t_180 = 28,02 min` vs `22,1–23,8 min` nos demais), levando o limiar puro a atrasar `+3,97 min`.
  - `log19` teve corte visual tardio (`30 min`), mas sua curva óptica subiu rápido (`t_180 = 23,17 min`, `R_cut = 2,034`), levando todos os modelos ópticos a adiantar ~2–3 min.

---

## 3. Resultados Consolidados (Melhores Modelos por Protocolo)

Tabela completa dos 15 modelos em [dec2_benchmark_summary.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/dec2_study/dec2_benchmark_summary.csv) e ensaio por ensaio em [dec2_benchmark_per_trial.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/dec2_study/dec2_benchmark_per_trial.csv).

| Protocolo | Modelo Destaque | MAE Alarme Sim. (min) | Viés (min) | MAE a -5 min | MAE a -2 min | Miss Antes Corte | Erro Penalizado (60m) | Cobertura Intervalo | Largura -15m → -2m (min) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LOO_Dec2`** | **`KNN_Trajetoria_Causal`** | **0,72** (43 s) | -0,20 | **0,67** | **0,67** | 62% | 37,96 | 78% | **2,1 → 1,4** |
| **`LOO_Dec2`** | **`Ensemble_Causal_Dec2_Margem0.8m`** | **1,03** (62 s) | -0,36 | 0,92 | 0,81 | **38%** | **23,19** | **86%** | **3,8 → 2,9** |
| **`LOO_Dec2`** | `ML_v2_huber` | 1,18 | **-0,02** | 1,10 | 1,17 | 50% | 30,60 | 76% | 3,9 → 2,9 |
| **`LOO_Dec2`** | *Ref. Limiar Red Puro (causal)* | *1,44* | *+0,08* | *1,99* | *1,46* | *50%* | *30,68* | *81%* | *7,3 → 4,7* |
| **`LODO_Dec2`** (`27/11 ↔ 01/12`) | **`ML_v2_huber`** | **0,99** (59 s) | +0,30 | **1,08** | **1,13** | 50% | 30,35 | 71% | 8,6 → 5,2 |
| **`LODO_Dec2`** (`27/11 ↔ 01/12`) | `KNN_Trajetoria_Causal` | 1,16 | **+0,05** | 1,22 | 1,22 | 50% | 30,56 | 69% | **2,8 → 2,0** |
| **`LODO_Dec2`** (`27/11 ↔ 01/12`) | `Limiar_Red_Puro` | 1,30 | +0,05 | 1,87 | 1,51 | **38%** | **23,13** | **80%** | 7,8 → 4,8 |
| **`LODO_Dec2`** (`27/11 ↔ 01/12`) | *Ref. Relógio Fixo* | *1,13* | *-0,23* | *1,12* | *1,12* | *50%* | *30,68* | *61%* | *2,8 → 1,7* |
| **`Incremental_Nov18+Dec2`** | **`ML_v2_huber`** | **0,77** (46 s) | -0,36 | **0,78** | **0,56** (33 s) | 62% | 38,06 | **100%** | 12,7 → 7,5 |
| **`Incremental_Nov18+Dec2`** | **`Ensemble_Causal_Dec2_Margem0.8m`** | 1,35 | -0,98 | 1,03 | **0,66** (40 s) | **12%** | **8,67** | **100%** | 10,6 → 6,8 |
| **`Transfer_Nov18 → Dec2`** | **`Ensemble_Causal_Dec2`** | **2,35** | -1,23 | 3,82 | **1,63** | **12%** | **9,29** | **100%** | 17,4 → 9,9 |
| **`Transfer_Nov18 → Dec2`** | `Hibrido_Limiar_ML_RGB` | **2,35** | -1,86 | **2,19** | 1,69 | **12%** | 9,61 | 98% | **14,5 → 8,8** |

---

## 4. Desempenho Ensaio por Ensaio (`Incremental_Nov18_plus_Dec2` — `ML_v2_huber`)

Comparação direta do erro de alarme (`+` atraso / `-` adiantamento) entre o limiar simples de `Red` e o novo `ML_v2_huber` com features causais enriquecidas (`R0`, `B0`, `t_120`, `t_150`, `R/R0`, `G/G0`, `B/B0`, derivadas e desaceleração):

| Ensaio | Data | Corte Visual (min) | `Limiar_Red_Puro` (`LOO_Dec2`) | `KNN_Trajetoria` (`LOO_Dec2`) | **`ML_v2_huber` (`Nov18 + Dec2`)** | Erro `ML_v2_huber` a -2 min |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `log16` | 27/11 | 28,0 | +3,97 min | +0,47 min | **+0,22 min (13 s)** | 0,34 min |
| `log17` | 27/11 | 28,0 | -0,65 min | -0,65 min | **+0,10 min (6 s)** | 0,09 min |
| `log18` | 27/11 | 28,0 | +1,27 min | +0,52 min | **-0,48 min (29 s)** | 0,42 min |
| `log19` | 27/11 | 30,0 | -3,31 min | -2,31 min | -3,06 min | 2,07 min |
| `log20` | 01/12 | 27,0 | +0,65 min | +0,40 min | **+0,40 min (24 s)** | 0,26 min |
| `log21` | 01/12 | 28,0 | -1,22 min | -0,72 min | **-0,97 min (58 s)** | 0,66 min |
| `log22` | 01/12 | 27,0 | +0,19 min | +0,44 min | **+0,44 min (26 s)** | 0,15 min |
| `log23` | 01/12 | 27,0 | -0,27 min | +0,23 min | **+0,48 min (29 s)** | 0,51 min |
| **MAE Médio** | — | — | **1,44 min** | **0,72 min (43 s)** | **0,77 min (46 s)** | **0,56 min (33 s)** |

> **Destaque**: no modo incremental (`Nov18 + Dec2`), **`ML_v2_huber` acertou 7 de 8 ensaios abaixo de 1 minuto (6 deles abaixo de 30 segundos!)**, reduzindo o erro de `log16` de `+3,97 min` para apenas **`+0,22 min`**.

---

## 5. Gráficos Gerados

- Comparação dos 15 modelos nos 4 protocolos: [dec2_15_models_comparison.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/dec2_study/dec2_15_models_comparison.png)
- Trajetórias (previsão pontual + intervalo 80%) em `LOO_Dec2` (`KNN_Trajetoria_Causal`): [best_trajectories_LOO_Dec2_KNN_Trajetoria_Causal.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/dec2_study/best_trajectories_LOO_Dec2_KNN_Trajetoria_Causal.png)
- Trajetórias em `LODO_Dec2` (`ML_v2_huber`): [best_trajectories_LODO_Dec2_ML_v2_huber.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/dec2_study/best_trajectories_LODO_Dec2_ML_v2_huber.png)
- Trajetórias em `Incremental_Nov18_plus_Dec2` (`ML_v2_huber`): [best_trajectories_Incremental_Nov18_plus_Dec2_ML_v2_huber.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/dec2_study/best_trajectories_Incremental_Nov18_plus_Dec2_ML_v2_huber.png)
- Trajetórias em `Transfer_Nov18_to_Dec2` (`Ensemble_Causal_Dec2`): [best_trajectories_Transfer_Nov18_to_Dec2_Ensemble_Causal_Dec2.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/dec2_study/best_trajectories_Transfer_Nov18_to_Dec2_Ensemble_Causal_Dec2.png)

---

## 6. Recomendação Prática para Uso no Sensor

- **Se o objetivo for menor erro absoluto na previsão pontual**: usar **`ML_v2_huber`** treinado no histórico acumulado do QY-31 (`Nov18 + Dec2` + novos dias), que atingiu **0,77 min** no alarme e **0,56 min (33 s)** a 2 min do corte, e foi também o **#1 entre dias diferentes (`0,99 min` em `LODO_Dec2`)**.
- **Se o objetivo for minimizar risco de perder o ponto de corte (atraso)**: usar **`Ensemble_Causal_Dec2_Margem0.8m`**, que combina `ML_v2_huber`, `ML_v2_ridge`, `SVR`, `KNN_Trajetoria` e `Limiar_Optico_Red` com margem preventiva de `0,8 min`, alcançando **88% de disparos antes do corte** (`Erro Penalizado = 8,67 min`), **0,66 min** de erro a -2 min e **100% de cobertura** no intervalo provável.
