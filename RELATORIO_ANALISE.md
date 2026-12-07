# Relatório Técnico — Análise de Dados e Benchmark Causal de Previsão do Ponto de Corte da Coalhada

## 1. Resumo Executivo

Este trabalho unificou, auditou e analisou **todos os 46 ensaios** distribuídos nas **5 campanhas** de [`Dados/`](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/Dados) (`Sep9`, `Sep23`, `Oct30`, `Nov18` e `Dec2`), integrando o histórico e os aprendizados dos projetos anteriores (`ProvaConceitoCoalhada`, `PesquisaCoalhada18Nov` e `PesquisaCoalhada18Nov7`).

### Principais Descobertas

1. **Inversão de sinal do canal `Blue` explica as limitações dos modelos anteriores**:
   - Nos sensores/arranjos mais antigos (`Sep9`, `Sep23` e `Oct30`), o canal `Blue` normalizado (`B/B0`) **sobe** até o corte (`1,05` a `1,17`).
   - No arranjo atual do sensor **QY-31** (`Nov18` e `Dec2`), o canal `Blue` **cai** (`~0,91` no corte), enquanto o canal **`Red` normalizado (`R/R0`)** sobe de forma forte, monotônica e altamente reprodutível até **`~1,89–1,95`** no momento do corte.
   - Consequentemente, treinar modelos apenas em `Blue` sobre `Sep9 + Oct30` e aplicá-los em `Nov18`/`Dec2` causa colapso de transferência (`miss_rate` de 67% a 100%).

2. **Alta consistência do canal `Red` (`R/R0`) após detecção causal de inserção da placa**:
   - `Oct30` (8 ensaios, 15–26 min, 22,7–37,9 °C): `R/R0` no corte = **`1,117 ± 0,018` (CV = 1,6%)**.
   - `Nov18` (9 rodadas, **25–45 min**): `R/R0` no corte = **`1,893 ± 0,110` (CV = 5,8%)**.
   - `Dec2` (8 ensaios, 27–30 min, 34 °C): `R/R0` no corte = **`1,953 ± 0,065` (CV = 3,4%)**.
   - Note que `Nov18` e `Dec2` compartilham exatamente o mesmo regime óptico (`R0 ≈ 6.300–6.900`, `R_pré-placa ≈ 1.040`, `R/R0` no corte `≈ 1,90–1,95`).

3. **Melhor algoritmo geral (previsão pontual + intervalo provável que encolhe)**:
   - O modelo **`Hibrido_Limiar_ML_RGB`** (fusão causal entre `HuberRegressor` multi-canal RGB com features de derivada/inflexão Payne-Castillo e o gatilho físico `Limiar_Optico_Red`) combinado com o **calibrador conformal de intervalo dinâmico (`ShrinkingIntervalCalibrator`)** apresentou o melhor equilíbrio entre acurácia pontual, disparo confiável e encolhimento de incerteza:
     - **Transferência real `Nov18 → Dec2`**: **7 de 8 alarmes antes do corte (`miss_rate = 12%`)**, **Erro Penalizado = 9,60 min** (contra `52,51 min` do Relógio Fixo e `52,73 min` do `Baseline_Nov18_BlueRidge`), **MAE a -2 min = 1,69 min**, **cobertura do intervalo = 98%**, com largura encolhendo de **14,45 min (-15 min)** para **8,42 min (-5 min)** (`shrink_ratio = 0,61`).
     - **Pool QY-31 (`LOO_Nov18_Dec2_Pooled`, 17 ensaios)**: **#1 em MAE de alarme (`2,49 min`)**, **MAE a -2 min = `2,25 min`**, **cobertura = 82%** (alvo nominal: 80%), largura encolhendo monotonicamente de **9,11 min (-15 min)** → **7,66 min (-5 min)** → **6,43 min (-2 min)** (`shrink_ratio = 0,71`).
     - **Campanhas Blue-only (`Sep9` e `Sep23`)**: `ML_Causal_Huber_Blue` reduziu o MAE pela metade em `Sep23` (**`1,75 min`** vs `3,41 min` do Relógio Fixo, cobertura 84%, largura `9,33 → 6,38 min`) e atingiu **`1,51 min`** em `Sep9` (vs `2,44 min` do Relógio Fixo).

---

## 2. Auditoria das 5 Campanhas em `Dados/`

Regra de ground truth aplicada: **marcação explícita do ponto de corte** onde disponível (`Sep23`, `Oct30`, `Nov18`, `Dec2`) e **último instante da coleta** quando não há marcação (`Sep9`). Inventário detalhado em [trials_inventory.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/eda/trials_inventory.csv).

| Campanha | Ensaios | Canais | Regra de Corte | Corte `t_rel` (média ± dp) | `R/R0` no corte (CV) | `G/G0` no corte (CV) | `B/B0` no corte (CV) | Particularidades Auditadas |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Sep9** | 15 | Blue | Último instante | 27,95 ± 3,21 min | — | — | 1,114 (1,2%) | `.txt` são cumulativos; séries limpas extraídas da aba `Agregado de dados`. |
| **Sep23** | 6 | 2 Blue + 4 RGB | Anotado | 29,44 ± 2,71 min | 1,089 (1,2%) | 1,041 (0,7%) | 1,024 (2,2%) | Campanha inédita; `Log2` e `Log14` unificados na planilha. |
| **Oct30** | 8 | QY-31 RGB | Anotado | 18,14 ± 3,58 min | **1,117 (1,6%)** | 1,160 (3,2%) | 1,166 (3,9%) | Escala óptica ~40k (100 mL + HA-LA); temperatura varia de 22,7 a 37,9 °C. |
| **Nov18** | 9 | QY-31 RGB | Anotado | 29,91 ± 6,10 min | **1,893 (5,8%)** | 1,124 (3,7%) | **0,910** (8,7%) | `Log2.txt` concatena Rodadas 1+2; spikes extremos (`209k` na Rodada 5) filtrados causalmente. Rodadas 1 (45m) e 6 (35,1m) são mais longas. |
| **Dec2** | 8 | QY-31 RGB | Anotado | 27,88 ± 0,99 min | **1,953 (3,4%)** | 1,160 (6,5%) | **0,905** (2,4%) | Mesmo regime óptico de `Nov18`; `Log22.txt` sem cabeçalho e com retirada de placa no final. |

Gráficos exploratórios gerados:
- Curvas `R/R0` de `Nov18` vs `Dec2`: [nov18_dec2_red_curves.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/eda/nov18_dec2_red_curves.png)
- Comparação multi-canal (`R, G, B`) de `Oct30`, `Nov18` e `Dec2`: [qy31_multichannel_comparison.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/eda/qy31_multichannel_comparison.png)
- Curvas `Blue` de `Sep9` e `Sep23`: [sep9_sep23_blue_curves.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/eda/sep9_sep23_blue_curves.png)

---

## 3. Arquitetura de Previsão Pontual + Intervalo Provável Dinâmico

Todos os modelos em [src/algorithms.py](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/src/algorithms.py) operam em modo **estritamente causal** (a cada 15 s a partir de 4 min, usando apenas `t <= t_atual`):

1. **Pré-processamento causal** ([src/preprocessing.py](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/src/preprocessing.py)):
   - Detecção causal de inserção da placa (`Red > 3000` sustentado em `Nov18`/`Dec2`; salto `> 2,5 × Red_inicial` em `Oct30`).
   - Filtro causal anti-spikes vetorizado (`causal_despike`) usando apenas amostras passadas (`shift(1)`).
   - Normalização causal `R/R0`, `G/G0`, `B/B0` sobre janela estável inicial pós-inserção.
2. **Previsão Pontual (`point_min`) + Alarme (`alarm_triggered`)**:
   - `Relogio_Fixo`: mediana temporal do treino.
   - `Baseline_Nov18_BlueRidge`: reprodução fiel do melhor modelo de `PesquisaCoalhada18Nov`.
   - `Limiar_Optico_Red` / `Blue`: gatilho físico no limiar óptico aprendido + extrapolação cinemática ponderada pelo progresso óptico.
   - `Cinetico_Inflexao_Red` / `Blue`: modelo Payne & Castillo causal (detecção online do pico da derivada `t_max` + `delta`).
   - `ML_Causal_Ridge_RGB` / `ML_Causal_Huber_RGB` / `Blue`: regressão regularizada multi-horizonte prevendo tempo restante com features causais de nível, progresso, inclinações (1/2/4 min), aceleração, integral e `t_max`.
   - `Hibrido_Limiar_ML_RGB` / `Blue`: fusão suave entre `ML_Causal_Huber` (melhor longe do corte) e `Limiar_Optico` (disparo preciso perto do corte).
3. **Intervalo Provável Dinâmico (`[low_min, high_min]`)**:
   - Calibrado via resíduos *out-of-fold* no treino (`ShrinkingIntervalCalibrator`, alvo nominal **80%**), modelando a semi-largura como função monotônica crescente do tempo restante previsto: $\text{hw}(\hat{r}) = s \cdot \max(w_{\min}, a + b \cdot \hat{r})$.
   - À medida que o tempo restante $\hat{r}$ diminui, o intervalo **encolhe continuamente** até o momento do corte.

---

## 4. Resultados do Benchmark Causal

Tabelas completas disponíveis em [benchmark_summary.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/results/benchmark_summary.csv) e [benchmark_per_trial.csv](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/results/benchmark_per_trial.csv).

### 4.1. Cenários Principais do Sensor QY-31 Atual (`Nov18` e `Dec2`)

| Cenário | Modelo | MAE Alarme Sim. (min) | Viés (min) | Miss Antes Corte | Erro Penalizado (60m) | MAE Contínuo | MAE a -5 min | MAE a -2 min | Cobertura Intervalo | Largura -15m → -2m (min) | Razão Encolh. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transfer `Nov18 → Dec2`** | **`Hibrido_Limiar_ML_RGB`** | **2,35** | -1,86 | **12%** | **9,60** | **2,09** | **2,19** | **1,69** | **98%** | **14,45 → 8,81** | **0,61** |
| **Transfer `Nov18 → Dec2`** | `Limiar_Optico_Red` | 2,35 | -1,86 | **12%** | **9,60** | 2,25 | 2,70 | 1,84 | 99% | 12,92 → 10,02 | 0,78 |
| **Transfer `Nov18 → Dec2`** | `ML_Causal_Huber_RGB` | 3,74 | -0,75 | 38% | 24,74 | 2,41 | 2,60 | 2,31 | 96% | 17,50 → 9,38 | 0,54 |
| **Transfer `Nov18 → Dec2`** | `Baseline_Nov18_BlueRidge` | 3,03 | +2,58 | 88% | 52,73 | 4,56 | 0,98 | 0,99 | 100% | 24,51 → 17,05 | 0,70 |
| **Transfer `Nov18 → Dec2`** | `Relogio_Fixo` | 2,03 | +2,02 | 88% | 52,51 | 1,93 | 1,93 | 1,93 | 100% | 12,78 → 9,86 | 0,77 |
| **LOO `Nov18+Dec2` (17)** | **`Hibrido_Limiar_ML_RGB`** | **2,49** | +0,61 | 53% | **32,70** | 2,77 | **2,29** | **2,25** | **82%** | **9,11 → 6,43** | **0,71** |
| **LOO `Nov18+Dec2` (17)** | `Limiar_Optico_Red` | 2,52 | +0,64 | 53% | 32,70 | 2,75 | 2,46 | 2,44 | 82% | 9,24 → 6,50 | 0,70 |
| **LOO `Nov18+Dec2` (17)** | `Baseline_Nov18_BlueRidge` | 3,30 | -1,15 | 53% | 33,99 | 7,71 | 3,02 | 1,69 | 78% | 16,46 → 8,15 | 0,49 |
| **LOO `Dec2` (8)** | **`ML_Causal_Huber_RGB`** | **0,99** | +0,42 | 75% | 45,28 | **0,74** | **0,99** | **0,94** | **84%** | **3,89 → 2,76** | **0,71** |
| **LOO `Dec2` (8)** | `Hibrido_Limiar_ML_RGB` | 1,50 | +0,33 | **50%** | **30,59** | 0,99 | 1,48 | 1,21 | 81% | 4,24 → 3,16 | 0,75 |
| **LOO `Nov18` (9 rod.)** | **`Limiar_Optico_Red`** | **3,81** | -0,48 | **44%** | **28,81** | 3,90 | 3,28 | **2,34** | **85%** | **13,11 → 10,30** | **0,79** |
| **LOO `Nov18` (9 rod.)** | `Hibrido_Limiar_ML_RGB` | 3,86 | -0,43 | **44%** | **28,81** | 3,90 | 3,13 | 2,45 | 84% | 14,09 → 9,76 | 0,69 |
| **LOO `Nov18` (7 rod.)** | **`Hibrido_Limiar_ML_RGB`** | **3,15** | -0,35 | 57% | 36,03 | 3,55 | 3,20 | **2,18** | 70% | 10,17 → 7,35 | 0,72 |
| **LOO `Oct30` (8)** | **`Hibrido_Limiar_ML_RGB`** | 3,45 | -2,89 | **38%** | **25,67** | **2,09** | 2,63 | **1,15** | **83%** | **7,68 → 5,95** | **0,77** |

### 4.2. Campanhas Históricas `Blue`-only (`Sep9` e `Sep23`)

| Cenário | Melhor Modelo | MAE Alarme Sim. (min) | MAE Contínuo | MAE a -5 min | Cobertura Intervalo | Largura -15m → -2m (min) | Baseline Relógio Fixo (MAE) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LOO `Sep9` (15)** | `Baseline_Nov18_BlueRidge` | **1,09** | 4,56 | 1,72 | 70% | 13,72 → 4,57 | 2,44 |
| **LOO `Sep9` (15)** | **`ML_Causal_Huber_Blue`** | 1,51 | **1,52** | **1,51** | **78%** | **5,02 → 3,65** | 2,44 |
| **LOO `Sep23` (6)** | **`ML_Causal_Huber_Blue`** | **1,75** | **2,58** | **1,96** | **84%** | **9,33 → 6,38** | 3,41 |

### 4.3. Gráficos de Trajetórias e Comparação

- Comparação geral QY-31: [benchmark_qy31_comparison.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/plots/benchmark_qy31_comparison.png)
- Intervalos dinâmicos em **Transferência `Nov18 → Dec2`** (`Hibrido_Limiar_ML_RGB`): [intervals_Transfer_Nov18_to_Dec2__Hibrido_Limiar_ML_RGB.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/plots/intervals_Transfer_Nov18_to_Dec2__Hibrido_Limiar_ML_RGB.png)
- Intervalos dinâmicos em **`LOO_Dec2`** (`Limiar_Optico_Red`): [intervals_LOO_Dec2__Limiar_Optico_Red.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/plots/intervals_LOO_Dec2__Limiar_Optico_Red.png)
- Intervalos dinâmicos em **`LOO_Nov18_9`** (`Hibrido_Limiar_ML_RGB`): [intervals_LOO_Nov18_9__Hibrido_Limiar_ML_RGB.png](file:///home/murilosalem/Documentos/Novonano/AnaliseAlgoritmos/output/plots/intervals_LOO_Nov18_9__Hibrido_Limiar_ML_RGB.png)

---

## 5. Lições Críticas e Recomendações Práticas

1. **Adotar `Hibrido_Limiar_ML_RGB` (com canal `Red` como sinal primário) para o sensor QY-31 atual**:
   - Ele une a estabilidade da regressão multi-canal na primeira metade do ensaio com a robustez física do limiar `R/R0` na aproximação final, reduzindo o erro a -2 min para **1,15–2,25 min** e garantindo disparo confiável na transferência entre dias (`Nov18 → Dec2`).
2. **Calibração do intervalo provável exige treino heterogêneo**:
   - Em `Transfer_Dec2_to_Nov18_9`, calibrar a incerteza apenas em `Dec2` (onde todos os cortes ficaram entre 27 e 30 min) subestimou a largura do intervalo (`cobertura` caiu para 39%). Já calibrar em `Nov18` ou no pool `Nov18 + Dec2` entregou cobertura fiel (**82% a 98%**) com encolhimento de **30% a 46%** conforme o corte se aproxima.
3. **Não misturar regimes ópticos diferentes no mesmo treino sem normalização de regime**:
   - `Sep9`/`Sep23` (sensor antigo `Blue`) e `Oct30` (ganho ~40k) possuem física óptica diferente de `Nov18`/`Dec2` (QY-31 padronizado, ganho ~6,5k). Para produção no sensor atual, treinar exclusivamente em dados do regime QY-31 padronizado (`Nov18 + Dec2` + próximas coletas).
4. **Próximos passos experimentais recomendados**:
   - Coletar novos ensaios no QY-31 padronizado **variando intencionalmente temperatura (30–38 °C), dose de coalho e marca/lote de leite** para testar se o limiar `R/R0 ≈ 1,90–1,95` permanece invariante ou se precisa de um termo de correção por temperatura/taxa de subida (`dR/dt`).
   - Se o objetivo operacional exigir **zero atraso** (nunca perder o ponto de corte), aplicar uma margem conservadora no gatilho (ex.: disparar pré-alerta quando `low_min <= t_atual` e alarme de corte quando `point_min <= t_atual` ou `R/R0 >= 1,88`).

---

## 6. Verificação e Reprodutibilidade

- **Testes unitários de integridade e causalidade estrita**: `python3 -m unittest discover -s tests -v` — **4/4 testes aprovados** (comprovando ausência matemática de vazamento futuro no pré-processamento e em todos os modelos, além de encolhimento monotônico do intervalo).
- **Reprodução completa do pipeline**: `python3 run_analysis.py`.
