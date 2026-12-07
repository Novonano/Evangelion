# Evangelion — Router Automático de Pré-processamento e Algoritmo

Pacote autocontido que recebe de **5 a 20+ séries temporais** de uma receita de coagulação (em uma subpasta de `input/`), diagnostica automaticamente a receita e escolhe de forma **estritamente causal** o melhor par `(Pré-processamento, Algoritmo)` — com suporte opcional a **otimização por Algoritmo Genético (`--genetic`)** sem *overfitting*.

---

## Estrutura

```text
Evangelion/
├── input/                    # Subpastas com as séries de cada receita (ex.: input/ReceitaX/)
├── output/                   # Criada automaticamente: bundle .pkl, JSON, relatório e gráficos
├── evangelion/
│   ├── io_loader.py          # Leitor universal (.txt/.csv + metadata.csv ou .xlsx legado)
│   ├── profiler.py           # Etapa 1: Diagnóstico automático (canal primário, baseline, dias, outliers)
│   ├── preprocessing.py      # Etapa 2A: Pré-processamento causal (inserção, Hampel, Ratio/Log, SMA/LocalLinear)
│   ├── models.py             # Etapa 2B: Modelos M0..M6 escalonados por n + intervalo que encolhe + 2 estágios
│   ├── genetic.py            # Modo --genetic: busca evolutiva causal de 16 genes (prep + modelo + fusão)
│   ├── router.py             # Etapas 3-5: Validação LODO/LOO, guarda causal, Scorecard, Navalha de Occam e Bundle
│   └── cli.py                # Interface de linha de comando
├── run_evangelion.py         # Ponto de entrada da CLI
├── requirements.txt          # Dependências Python
└── tests/
    └── test_evangelion.py    # Testes unitários (causalidade, I/O, roteamento, GA e serialização)
```

---

## Instalação

```bash
cd Evangelion
pip install -r requirements.txt
```

---

## Formato de Entrada (`input/`)

Coloque cada receita em uma subpasta dentro de `input/` (ex.: `input/ReceitaX/`). A pasta `output/` **não precisa existir previamente** — ela é criada automaticamente.

O ponto de corte real (`cut_min`) é detectado automaticamente na seguinte prioridade:
1. Arquivo `metadata.csv` na pasta da receita (colunas `trial_id` e `cut_min`, opcionalmente `day_id`).
2. Planilha `.xlsx` de resumo legado (ex.: `ResumoDados*.xlsx`, `Analise_*.xlsx`) com tempos de corte anotados.
3. Coluna/marcador explícito dentro do `.txt`/`.csv` da série temporal (quando presente).
4. Fallback: último instante válido da série (quando o registro termina exatamente no corte).

---

## Como Usar (CLI)

Execute dentro da pasta `Evangelion/`:

### 1. Router Padrão (rápido, segundos)
```bash
# Processar todas as receitas presentes em input/
python3 run_evangelion.py

# Processar uma receita específica mostrando todos os candidatos avaliados
python3 run_evangelion.py --input input/ReceitaX --output output --all

# Modo focado em evitar atrasos no corte (menor taxa de miss)
python3 run_evangelion.py --input input/ReceitaX --output output --modo seguro --all
```

### 2. Modo Algoritmo Genético (`--genetic`)
```bash
# Busca genética padrão (pop=48, generations=25, teto=10 min) com tabela completa
python3 run_evangelion.py --input input/ReceitaX --output output --genetic --all

# Busca genética profunda com teto de tempo estendido (ex.: até 28 min)
python3 run_evangelion.py --input input/ReceitaX --output output_genetic_30m \
  --genetic --pop 240 --generations 120 --max-minutes 28 --seed 42 --all

# Rodar busca genética em todas as subpastas de input/
python3 run_evangelion.py --genetic --all
```

### Referência Completa de Argumentos

| Argumento | Padrão | Descrição |
| :--- | :---: | :--- |
| `--input` | `input` | Subpasta de uma receita (ex.: `input/ReceitaX`) ou pasta raiz com várias receitas |
| `--output` | `output` | Pasta de saída (criada automaticamente) |
| `--modo` | `precisao` | Objetivo de decisão: `precisao` (menor MAE/P90) ou `seguro` (penaliza atrasos/miss) |
| `--all` | `False` | Mostra progresso por geração, todos os pré-processamentos/algoritmos e o ranking completo |
| `--genetic` | `False` | Ativa otimização evolutiva de pipeline ponta a ponta (16 genes causais) |
| `--pop` | `48` | Tamanho da população por geração no Algoritmo Genético |
| `--generations` | `25` | Máximo de gerações (encerra antes se ficar 6 gerações seguidas sem melhora) |
| `--max-minutes` | `10.0` | Teto máximo de tempo (em minutos) para a busca genética por receita |
| `--seed` | `42` | Semente aleatória para reprodutibilidade |

---

## Regra de Decisão: `GENETICO` vs `ROUTER_PADRAO`

Quando `--genetic` está ativo:
1. O **Router Padrão** roda normalmente como linha de base.
2. O **Algoritmo Genético** evolui combinações de pré-processamento, família de modelo, features, hiperparâmetros, fusão e margem usando cache estritamente causal e penalização por complexidade e instabilidade entre folds.
3. O **Top-5 genético** é reconstruído como modelo standalone (`GeneticPipelineModel`) e reavaliado sob **exatamente as mesmas normas** do Router Padrão:
   - Mesmo guarda de causalidade (zero vazamento futuro);
   - Mesmo protocolo de validação (`LODO+LOO` quando há múltiplos dias, ou `LOO`);
   - Mesmo score composto e mesma **Navalha de Occam** (`0,15 min` de tolerância de empate a favor do modelo mais simples).
4. O vencedor genético **só substitui** o vencedor do Router Padrão se superá-lo nessas normas. O terminal, o `diagnostic_summary.json` e o `RELATORIO_EVANGELION.md` informam explicitamente a origem (`winner_source`: **`GENETICO`** ou **`ROUTER_PADRAO`**).

---

## Artefatos Gerados (`output/<Receita>/`)

- `recipe_bundle.pkl` — modelo vencedor treinado + pré-processamento + calibrador de intervalo pronto para produção
- `diagnostic_summary.json` — diagnóstico da receita, métricas completas e campo `winner_source`
- `RELATORIO_EVANGELION.md` — relatório legível com ranking completo e avisos de qualidade
- `winner_validation_per_trial.csv` — erros individuais (alarme e `-2 min`) por ensaio
- `ranking_candidatos.png` e `series_previsao_vs_anotado.png` — gráficos comparativos

Quando `--genetic` está ativo, são salvos adicionalmente:
- `best_genome.json` — os 16 genes exatos do melhor pipeline genético
- `genetic_history.csv` — evolução do fitness/MAE por geração
- `top_genomes.csv` — melhores genomas únicos encontrados
- `evolucao_genetica.png` — curva de convergência genética comparada ao Router Padrão

---

## Como Usar o Modelo Congelado em Tempo Real (Python)

O `RecipeBundle` funciona de forma idêntica tanto para modelos do **Router Padrão** quanto para modelos vencedores do **Algoritmo Genético**:

```python
import pandas as pd
from evangelion import RecipeBundle

bundle = RecipeBundle.load("output/ReceitaX/recipe_bundle.pkl")
# `prefix_df` contém apenas as leituras recebidas até o instante atual (time_min, red, green, blue)
fc = bundle.predict_realtime(prefix_df)

print(
    f"t={fc.t_now:.2f}m | estágio={fc.stage} | "
    f"corte previsto={fc.point_min:.2f}m | intervalo=[{fc.low_min:.2f}, {fc.high_min:.2f}]m"
)
```

---

## Testes Automatizados

```bash
python3 -m unittest discover -s tests -v
```
