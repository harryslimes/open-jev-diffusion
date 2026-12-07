"""Fetch small upstream source files and immutable metadata, never weights."""
import concurrent.futures
import json
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ['AlexWortega/openjev', 'google/diffusiongemma-26B-A4B-it',
          'Dream-org/Dream-VLA-7B', 'GSAI-ML/LLaDA-V', 'GSAI-ML/LLaDA-o']

def get(url):
    with urllib.request.urlopen(url, timeout=90) as response:
        return response.read()

def fetch(model):
    pins = ROOT / 'research/sources.json'
    known = {r['model']:r['revision'] for r in json.loads(pins.read_text())} if pins.exists() else {}
    suffix = '/revision/' + known[model] if model in known else ''
    metadata = json.loads(get(f'https://huggingface.co/api/models/{model}{suffix}'))
    destination = ROOT / 'external' / model
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    paths = [x['rfilename'] for x in metadata['siblings']
             if x['rfilename'].endswith(('.py', '.md', '.json', '.sh', '.jinja'))
             and not x['rfilename'].endswith(('tokenizer.json', 'tokenizer_config.json'))]
    def download(path):
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(get(f'https://huggingface.co/{model}/resolve/{metadata["sha"]}/{path}'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(download, paths))
    return {'model': model, 'revision': metadata['sha'], 'files': paths,
            'accessed': '2026-09-17', 'gated': metadata.get('gated'),
            'license': metadata.get('cardData', {}).get('license')}

if __name__ == '__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        manifest = list(executor.map(fetch, MODELS))
    destination = ROOT / 'research' / 'sources.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))
