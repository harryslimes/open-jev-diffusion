"""Machine-checkable integration gates; not a certificate of research quality."""
import json
from pathlib import Path
from .verify_evidence import verify


def main():
    evidence=verify('results/raw')
    records=[json.loads((Path(item['path'])/'summary.json').read_text()) for item in evidence]
    result={}
    for name in ('openjev','diffusiongemma','dream_vla','llada_v'):
        rows=[r for r in records if r['policy']==name and r.get('purpose','evaluation')=='evaluation']
        scenarios=sorted(set(r['scenario'] for r in rows))
        result[name]=dict(live_episodes=len(rows),scenarios=scenarios,
            native_episodes=sum(r['mode']=='direct' for r in rows),
            adapted_episodes=sum(r['mode']=='adapted' for r in rows),
            generated_episodes=sum(r['mode']=='generate' for r in rows),
            measured_vram=any((r.get('peak_device_used_bytes') or r.get('peak_cuda_bytes') or 0)>0 for r in rows),
            sustained_live_gate=bool(rows),three_scenarios_gate=len(scenarios)>=3)
    result['all_diffusion_live']=all(result[n]['sustained_live_gate'] for n in ('diffusiongemma','dream_vla','llada_v'))
    result['note']='Review research, pinned setup, failures, adaptation, comparisons and final report separately.'
    Path('results/acceptance.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
