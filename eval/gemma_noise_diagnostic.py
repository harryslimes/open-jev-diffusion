"""Local-only identical-request traces; no GEPA or external proposer calls."""
import argparse
from pathlib import Path
import json
import imageio.v3 as imageio
from policies.diffusiongemma import DiffusionGemmaPolicy
from doom.combat import ACTIONS
from eval.run_episode import write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    source=Path('results/raw/gepa-gemma-sol-v2/episodes/0001-27042fa1beca-450')
    row=json.loads((source/'steps.jsonl').read_text().splitlines()[0])
    frame=imageio.imread(source/row['frame'])
    base=DiffusionGemmaPolicy(steps=1,max_num_seqs=4)
    base.set_noise_replicate(11)
    base.reset(dict(task='Kill enemies and avoid wasting shots.',actions=ACTIONS,ticks=8,
        action_durations={x:8 if x=='SHOOT' else 4 for x in ACTIONS}))
    base.llm.collective_rpc('enable_noise_trace')
    base.llm.collective_rpc('enable_layer_trace')
    for i in range(6):
        cleared=base.llm.collective_rpc('clear_idle_kv_cache') if i>=3 else None
        result=base.act_batch([frame],[{}],[[]])[0]
        write_json(a.output/f'trace-{i}.json',dict(scores=result.scores,
            cleared_caches=cleared,
            trace=base.llm.collective_rpc('drain_noise_trace'),
            diagnostics=base.llm.collective_rpc('noise_diagnostics')))
        print(i,result.scores,flush=True)


if __name__=='__main__':main()
