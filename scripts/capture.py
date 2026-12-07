"""Capture a long-running command's combined output without losing error evidence."""
import subprocess
import sys
from pathlib import Path

destination=Path(sys.argv[1]);destination.parent.mkdir(parents=True,exist_ok=True)
with destination.open('x') as log:
    result=subprocess.run(sys.argv[2:],stdout=log,stderr=subprocess.STDOUT)
raise SystemExit(result.returncode)
