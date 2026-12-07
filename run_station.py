#!/usr/bin/env python3
"""Ponto de entrada da estação WebSocket local do Evangelion.

Uso:
  python run_station.py
  python run_station.py --speed 30
  python run_station.py --host 127.0.0.1 --port 8080 --data-dir station_data --input-dir input --output-dir output
"""

from evangelion.station_server import main

if __name__ == "__main__":
    main()
