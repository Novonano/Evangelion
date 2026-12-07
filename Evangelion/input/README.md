# Subpasta `input/` — Entrada de Séries Temporais

Coloque cada nova receita em uma subpasta aqui dentro (ex.: `input/ReceitaX/`) contendo de **5 a 20 séries temporais** (`.txt` ou `.csv`).

## Formatos Aceitos Automaticamente

### 1. Formato Padrão (Recomendado para Novas Receitas)
- Arquivos `.txt` ou `.csv` (separados por `;` ou `,`), com ou sem o cabeçalho padrão do sensor (`===== LOG =====` / `QY-31 iniciado`).
- Colunas: `t(min);Red;Green;Blue` (ou `t(min);Blue`).
- Arquivo opcional **`metadata.csv`** na mesma subpasta:
  ```csv
  arquivo,corte_min,data,corte_relativo_placa
  Log01.txt,28.0,2026-12-10,true
  Log02.txt,27.5,2026-12-10,true
  Log03.txt,29.0,2026-12-11,true
  ```
- **Regra automática de corte**:
  1. Se `metadata.csv` informar `corte_min`, usa esse valor (somando `t_placa` se `corte_relativo_placa=true`).
  2. Se o próprio arquivo tiver uma coluna `corte` marcada, usa essa marcação.
  3. Se não houver nenhuma marcação, usa o **último instante da coleta**.

### 2. Formato Compatível com `Dados/`
Também reconhece automaticamente as planilhas `.xlsx` dos experimentos anteriores (`Sep9`, `Sep23`, `Oct30`, `Nov18`, `Dec2`).
