"""Write non-secret hardware/runtime provenance; never dumps environment variables."""
from datetime import datetime,timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import psutil

versions={}
for name in ('torch','transformers','vllm','vizdoom','numpy','imageio','psutil'):
    versions[name]=importlib.metadata.version(name)
result=dict(accessed=datetime.now(timezone.utc).isoformat(),platform=platform.platform(),
    python=platform.python_version(),cpu_count=psutil.cpu_count(),
    cpu_info=subprocess.check_output(['lscpu'],text=True),ram_bytes=psutil.virtual_memory().total,
    swap_bytes=psutil.swap_memory().total,versions=versions,
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,memory.total,driver_version',
                                  '--format=csv,noheader'],text=True).strip())
Path('results/environment.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
