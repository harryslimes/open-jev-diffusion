"""Fetch immutable upstream code revisions. Existing checkouts are verified only."""
from pathlib import Path
import subprocess

REPOSITORIES={
 'theo-openjev':('https://github.com/TheoLeeCJ/openjev','b4782a6c953f05c6255706d7a219f4e032af5b58'),
 'Dream-VLX':('https://github.com/DreamLM/Dream-VLX','a72fa4106eae97a923b531342fb692742809782f'),
 'LLaDA-V':('https://github.com/ML-GSAI/LLaDA-V','f8b02ce04b09f4f271fe55a3652059a73bbc7a32'),
 'LLaDA-o':('https://github.com/ML-GSAI/LLaDA-o','00b40b4123c730eaf765bba439f63dd1d453d152'),
}
for name,(url,sha) in REPOSITORIES.items():
    path=Path('external')/name
    if not path.exists():
        subprocess.run(['git','clone',url,str(path)],check=True)
        subprocess.run(['git','-C',str(path),'checkout','--detach',sha],check=True)
    actual=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    if actual!=sha: raise RuntimeError(f'{name}: expected {sha}, got {actual}; preserve local changes and resolve explicitly')
