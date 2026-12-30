"""A task farm: the five points of an H2 bond scan, two at a time.

This is the command ``mandacaru farm scan.toml --workers 2 --threads 1 --out data/scan.farm``
called from Python. Each point is a separate process with its own folder and run log; the
gathered table is ``data/scan.farm/scan.csv``. The farm needs the PAW dataset library (the
manifest uses ``PAW-LCAO``).
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "scan.farm")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)

subprocess.run([sys.executable, "-m", "mandacaru", "farm", os.path.join(HERE, "scan.toml"),
                "--workers", "2", "--threads", "1", "--out", OUT], check=True)

with open(os.path.join(OUT, "scan.csv")) as handle:
    print(handle.read())
