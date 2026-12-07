# Relatório — Modelos Especializados por Cluster (100% Sem Usar Data)

## 1. Protocolo Estritamente Agnóstico à Data e Causal

Em [src/cluster_models_benchmark.py](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/src/cluster_models_benchmark.py), avaliamos **7 algoritmos** em Leave-One-Trial-Out (LOO) nas **46 séries temporais** sem usar a informação de data/campanha em **nenhuma etapa**:
- Em cada dobra do LOO (deixando 1 ensaio de fora), o agrupamento Ward (`K = 4`) e os modelos especialistas são ajustados **apenas nos outros 45 ensaios**;
- O ensaio de teste é roteado **causalmente** pelo seu prefixo observado até `t <= 12 min` (zero vazamento futuro, zero uso de data);
- Testamos dois espaços de agrupamento sem data:
  1. **`Ward_Cinetico`**: 18 features cinéticas invariantes ao ganho do sensor;
  2. **`Ward_Sinal_Completo`**: 18 features cinéticas + amplitude relativa real e velocidade bruta observada até `12 min`.

---

## 2. Os 4 Clusters Descobertos Automaticamente (Sem Saber a Data)

### Modo `Ward_Cinetico` (Cinética Pura)
| Cluster | `n` | Corte Médio ± dp | Composição Real *(apenas para referência)* |
| :---: | :---: | :---: | :--- |
| **C1** | 15 | 25,4 ± 5,5 min | `Sep9: 5`, `Dec2: 5`, `Oct30: 3`, `Sep23: 1`, `Nov18: 1` |
| **C2** | 6 | 25,8 ± 8,8 min | `Oct30: 4`, `Nov18: 2` *(grupo extremo/heterogêneo)* |
| **C3** | 13 | 26,3 ± 4,2 min | `Nov18: 6`, `Sep23: 3`, `Dec2: 3`, `Oct30: 1` |
| **C4** | 12 | 29,7 ± 2,1 min | `Sep9: 10`, `Sep23: 2` |

### Modo `Ward_Sinal_Completo` (Cinética + Amplitude Física do Sinal)
| Cluster | `n` | Corte Médio ± dp | Composição Real *(apenas para referência)* |
| :---: | :---: | :---: | :--- |
| **C1** | 11 | 24,0 ± 5,4 min | `Sep9: 5`, `Oct30: 3`, `Dec2: 2`, `Sep23: 1` |
| **C2** | 6 | 25,8 ± 8,8 min | `Oct30: 4`, `Nov18: 2` |
| **C3** | 13 | **27,9 ± 2,9 min** | **`Nov18: 7`, `Dec2: 6`** *(separou sozinho o QY-31 atual!)* |
| **C4** | 16 | **28,2 ± 4,2 min** | **`Sep9: 10`, `Sep23: 5`, `Oct30: 1`** *(separou sozinho os antigos!)* |

---

## 3. Ranking Global dos 7 Algoritmos Por Cluster (46 Séries, 100% Sem Data)

Tabelas completas em [cluster_models_by_cluster.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/cluster_models/cluster_models_by_cluster.csv) e [cluster_models_per_trial.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/cluster_models/cluster_models_per_trial.csv).

### A. `Ward_Cinetico` (Melhor MAE Global = **`3,36 min`** — supera `Modelo_Por_Data` `3,57 min`!)

| Algoritmo | MAE Global | Viés | MAE `-5m` | MAE `-2m` | `<= 1m` | `<= 2m` | Miss | Erro Pen. | Cobertura | Largura `-15m→-2m` | Pré-Alerta OK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`7_Cluster_MoE_Soft_4Clusters`** | **3,36m** | +0,86m | **3,11m** | 3,34m | **35%** | **46%** | 59% | 36,47 | **74%** | **12,9 → 6,2m** | **67%** |
| `6_Cluster_Hibrido_Huber_KNN` | 3,74m | +1,12m | 3,51m | 3,76m | 24% | 37% | 63% | 39,14 | 73% | 13,1 → 6,8m | 63% |
| `3_Cluster_Huber_DirectCut` | 3,81m | +1,34m | 3,61m | 3,87m | 20% | 43% | 63% | 39,06 | 72% | 13,2 → 7,0m | 63% |
| *`1_Cluster_Relogio_Fixo` (ref.)* | *4,00m* | *+0,90m* | *4,03m* | *4,03m* | *35%* | *39%* | *52%* | *32,85* | *70%* | *12,8 → 5,7m* | *61%* |
| `5_Cluster_KNN_Trajetoria` | 4,05m | +1,49m | 3,45m | 3,62m | 33% | 41% | 52% | 32,59 | 73% | 12,8 → 6,3m | 65% |
| `4_Cluster_Huber_Onset` | 4,89m | +1,30m | 4,39m | 4,59m | 15% | 39% | 61% | 38,32 | 69% | 12,6 → 6,8m | 59% |
| `2_Cluster_Limiar_Optico` | 7,29m | -5,30m | 4,04m | **2,41m** | 15% | 28% | **43%** | **32,38** | 55% | 10,7 → 5,3m | 35% |

### B. `Ward_Sinal_Completo` (Melhor Cobertura = **`78,3%`** e Melhor Penalizado = **`27,69 min`**)

| Algoritmo | MAE Global | Viés | MAE `-5m` | MAE `-2m` | `<= 1m` | `<= 2m` | Miss | Erro Pen. | Cobertura | Largura `-15m→-2m` | Pré-Alerta OK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`7_Cluster_MoE_Soft_4Clusters`** | **3,51m** | +0,63m | **3,34m** | 3,48m | 26% | **48%** | 54% | 34,05 | **78%** | **13,1 → 6,7m** | 59% |
| **`5_Cluster_KNN_Trajetoria`** | **3,54m** | **+0,34m** | 3,46m | 3,13m | **30%** | 39% | **43%** | **27,69** | 76% | **12,7 → 6,5m** | 65% |
| *`1_Cluster_Relogio_Fixo` (ref.)* | *4,20m* | *+0,76m* | *4,30m* | *4,30m* | *15%* | *39%* | *50%* | *31,72* | *71%* | *13,3 → 6,6m* | *65%* |
| `6_Cluster_Hibrido_Huber_KNN` | 4,57m | +1,95m | 4,22m | 4,23m | 30% | 46% | 59% | 36,53 | 75% | 13,6 → 8,0m | **72%** |
| `3_Cluster_Huber_DirectCut` | 4,98m | +2,56m | 4,62m | 4,68m | 26% | 43% | 61% | 37,73 | 75% | 13,8 → 8,3m | **72%** |

---

## 4. Desempenho Detalhado Por Cluster (Sem Usar Data)

### MAE (min) por Cluster — `Ward_Cinetico`
| Cluster | `Relogio_Fixo` | `Huber_DirectCut` | `Hibrido_Huber_KNN` | **`MoE_Soft_4Clusters`** | Melhor no Cluster |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **C1** (`n=15`) | 4,20 | 3,62 | 3,54 | **3,52** | `MoE_Soft` (-16% vs relógio) |
| **C2** (`n=6`, extremo) | 9,80 | 9,94 | 9,97 | **6,89** | **`MoE_Soft` (-30% vs relógio!)** |
| **C3** (`n=13`) | 3,36 | 2,90 | **2,74** | 3,11 | `Hibrido_Huber_KNN` (-18%) |
| **C4** (`n=12`) | **1,55** | 1,95 | 1,96 | **1,65** | `Relogio_Fixo` / `MoE_Soft` |

### MAE (min) por Cluster — `Ward_Sinal_Completo`
| Cluster | `Relogio_Fixo` | `KNN_Trajetoria` | `Huber_DirectCut` | **`MoE_Soft_4Clusters`** | Melhor no Cluster |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **C1** (`n=11`) | 5,11 | 3,69 | **3,38** | 3,55 | `Huber_DirectCut` (-34% vs relógio!) |
| **C2** (`n=6`, extremo) | 8,88 | 8,51 | 18,58 | **8,02** | `MoE_Soft` |
| **C3** (`n=13`, QY-31 puro) | **2,41** | 2,52 | 2,80 | **2,45** | `Relogio_Fixo` / `MoE_Soft` |
| **C4** (`n=16`, antigos) | 3,29 | **2,41** | 2,75 | 2,66 | **`KNN_Trajetoria` (-27% vs relógio!)** |

---

## 5. Principal Lição Técnica

- **Por que `MoE_Soft_4Clusters` venceu em ambos os modos**: quando uma série cai em um cluster pequeno ou heterogêneo (como `C2`, `n=6`), modelos rígidos de 1 único cluster sofrem por baixa amostra. A **Mistura Suave de Especialistas (`MoE_Soft`)** combina os 4 especialistas de cluster ponderados pela distância causal até cada centroide, eliminando erros de fronteira e alcançando **`MAE = 3,36 min` nas 46 séries — melhor que usar um modelo separado por data (`3,57 min`), sem jamais precisar saber a data!**
- Além disso, o intervalo provável dinâmico manteve **encolhimento de ~50%** (`12,9 → 6,2 min`) com cobertura próxima do alvo (`74%–78%`).

---

## 6. Gráficos Gerados em [`gráficos/`](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos)

- Comparação dos 7 algoritmos dentro de cada Cluster (C1..C4) e Global: [cluster_algoritmos_comparacao_por_cluster.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos/cluster_algoritmos_comparacao_por_cluster.png)
- Tempo Real vs Previsto das 46 séries coloridas por Cluster: [cluster_real_vs_previsto_46_series.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos/cluster_real_vs_previsto_46_series.png)
- Trajetórias e intervalos dinâmicos por Cluster (`MoE_Soft`): [cluster_intervalos_melhor_modelo.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos/cluster_intervalos_melhor_modelo.png)
