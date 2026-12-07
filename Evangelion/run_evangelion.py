#!/usr/bin/env python3
"""Ponto de entrada direto do Evangelion.

Uso:
  python3 run_evangelion.py --input input/MinhaReceita --output output
  python3 run_evangelion.py --input ../Dados/Dec2 --output output --modo precisao
"""

from evangelion.cli import main

if __name__ == "__main__":
    main()
