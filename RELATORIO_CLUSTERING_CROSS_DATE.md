# Relatório — Agrupamento Cross-Date das 46 Séries e Comparação "Por Data" vs "Cross-Date"

## 1. Pergunta Respondida

> *"É possível agrupar séries temporais parecidas de datas diferentes (`Sep9`, `Sep23`, `Oct30`, `Nov18`, `Dec2`), e treinar modelos nesses grupos cross-date funciona melhor do que um modelo separado por data?"*

**Resposta direta: SIM — para 3 das 5 campanhas (`Sep9`, `Sep23` e `Nov18`) e na média global dos 46 ensaios, agrupar/misturar séries parecidas de datas diferentes superou o modelo isolado por data, com uma condição física clara: não misturar protocolos químicos diferentes (`Oct30`, 100 mL / corte ~18 min) com os demais (corte ~28–30 min) sem informar a receita.**

---

## 2. Como as 46 Séries se Agrupam Entre Datas

Usando o canal óptico primário de cada sensor (`Blue` em `Sep9` e `Sep23/Log1,Log2`; `Red` em `Sep23/Log12-16`, `Oct30`, `Nov18`, `Dec2`) com normalização invariante ao ganho do sensor (Z-score + **DTW** no prefixo estritamente causal `[1–12 min]`, e **Ward** sobre 18 features cinéticas invariantes de escala aos 12 min — **sem nunca informar a data**):

### A. Clusters DTW de Forma Pura `[1–12 min]`
- **Cluster 2 (`n=34` séries)**: reúne **todas** as curvas de `Dec2 (8)`, `Nov18 (9)`, `Oct30 (8)`, além de `Sep23 (4)` e `Sep9 (5)` — mostrando que **74% das séries de todas as datas têm a mesma assinatura inicial de subida**.
- **Cluster 1 (`n=10` séries)**: reúne `Sep9 (8)` + `Sep23 (2)` — séries de fase lag mais longa no sensor Blue antigo.

### B. Clusters Ward de Cinética Causal `[12 min]` (sem data)
| Cluster Ward | `Sep9` | `Sep23` | `Oct30` | `Nov18` | `Dec2` | Total | Corte Médio ± dp | Perfil |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 10 | 2 | 0 | 0 | 0 | **12** | 29,7 ± 2,1 min | Fase lag longa (`Blue` antigo) |
| **2** | 0 | 0 | 4 | 2 | 0 | **6** | 25,8 ± 8,8 min | Subida rápida/precoce |
| **3** | 0 | 3 | 1 | 6 | 3 | **13** | 26,3 ± 4,2 min | **Mix real de 4 datas** |
| **4** | 5 | 1 | 3 | 1 | 5 | **15** | 25,4 ± 5,5 min | **Mix real de 5 datas** |

### C. Exemplos de Pares Mais Parecidos Entre Datas Diferentes (DTW `[1–12 min]`)
- `Dec2/log21 (28,0m)` ↔ `Nov18/Rodada_8 (29,7m)` (DTW = `0,043`)
- `Sep23/Log14 (28,0m)` ↔ `Nov18/Rodada_4 (23,6m)` (DTW = `0,051`)
- `Sep23/Log16 (31,9m)` ↔ `Dec2/log21 (28,0m)` (DTW = `0,052`)
- `Oct30/log2 (13,9m)` ↔ `Nov18/Rodada_3 (24,4m)` (DTW = `0,053`) ← *mesma forma inicial, mas protocolo químico diferente!*

---

## 3. Teste Causal (LOO nos 46 Ensaios): Modelo Por Data vs Cross-Date

Tabela completa em [mae_alarm_por_data_vs_cross_date.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/cross_date_clustering/mae_alarm_por_data_vs_cross_date.csv) e [clusters_46_series.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/cross_date_clustering/clusters_46_series.csv).

| Campanha (`n`) | `1_Por_Data` (só mesma data) | `2_Global_46` (todas) | `3_Cluster_CrossDate` (DTW K=4) | `4_Vizinhos_CrossDate` (DTW K=10) | `Vizinhos_Feat12` (K=12) | **`Pool_Compativel`** *(Sep9+Sep23+Nov18+Dec2 / Oct30 sep.)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Sep9`** (15) | 2,25 min | **1,89 min** | 2,23 min | **1,96 min** (`h2=1,51`) | 2,31 min | 2,34 min |
| **`Sep23`** (6) | 3,49 min | 2,55 min (`h2=2,03`) | 3,15 min | **2,44 min (-30%)** | **2,33 min (-33%)** | 3,02 min |
| **`Oct30`** (8) | **2,24 min** | 6,61 min | 7,12 min | 6,80 min | 6,66 min | **2,24 min** |
| **`Nov18`** (9) | 9,45 min | **4,08 min (-57%)** | **5,00 min (-47%)** | 5,95 min | **5,20 min** | **5,57 min** |
| **`Dec2`** (8) | **0,81 min** | 2,31 min | 2,25 min | **0,94 min (`h2=0,85`)** | 1,62 min | 1,25 min |
| **`GLOBAL_46`** | 3,57 min | **3,30 min** | 3,75 min | **3,47 min** | **3,51 min** | **2,85 min (-20%)** |

---

## 4. Conclusões Práticas (Quando Agrupar Entre Datas vs Separar)

1. **Agrupar séries parecidas entre datas FUNCIONA MUITO BEM quando há poucos ensaios ou alta variabilidade**:
   - Em **`Sep23`** (só 6 ensaios), puxar os vizinhos mais parecidos de outras datas cortou o erro de `3,49` para **`2,33–2,44 min` (-33%)**.
   - Em **`Nov18`** (cortes de 25 a 45 min), usar séries de outras datas cortou o erro de `9,45` para **`4,08 min` (-57%)**.
   - Em **`Sep9`**, o modelo global/vizinhos cross-date caiu de `2,25` para **`1,89–1,96 min` (-16%)**.
2. **A armadilha descoberta (`Oct30`)**:
   - `Oct30` usou **100 mL de leite + 2 gotas de HA-LA** (corte médio `18,1 min`), enquanto as outras 4 datas cortam em `28–30 min`. Na forma normalizada até 12 min, curvas de `Oct30` parecem idênticas às de `Nov18`/`Dec2`, mas o corte ocorre 10 min antes! Por isso, **o agrupamento só deve misturar datas de protocolo químico compatível** — ou receber a **receita (volume / dose / temperatura)** como variável de entrada.
3. **Quando você já tem uma campanha padronizada (`Dec2`, 8 ensaios a 34 °C)**:
   - O modelo focado no mesmo regime (`Dec2` ou `Nov18 + Dec2` com features RGB completas, `MAE = 0,50–0,66 min`) continua superior às features invariantes de escala genéricas (`0,81–0,94 min`), porque aproveita a amplitude real `R/R_0` e os 3 canais `R, G, B`.

---

## 5. Gráficos Gerados em [`gráficos/`](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos)

- Dendrograma DTW + Mapa 2D (MDS) das 46 séries coloridas por data: [clustering_cross_date_46_series.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos/clustering_cross_date_46_series.png)
- Perfis cinéticos médios de cada cluster cross-date: [clustering_perfis_por_grupo.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos/clustering_perfis_por_grupo.png)
- Comparação de MAE (`Por_Data` vs `Global` vs `Cluster` vs `Vizinhos Cross-Date`): [comparacao_por_data_vs_cross_date.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/gráficos/comparacao_por_data_vs_cross_date.png)
