"""Sequential GPU experiment plan. Existing successful runs are not overwritten."""
import argparse
from pathlib import Path
import subprocess
import time

def execute(module,arguments,legacy=False):
    command=['docker','exec']
    if legacy: command+=['-e','PYTHONPATH=/opt/diffusion-legacy:/workspace']
    command+=['-e','TOKENIZERS_PARALLELISM=false','openjev-doom-research','python3','-m',module]+arguments
    output=arguments[arguments.index('--output')+1] if '--output' in arguments else None
    if output:
        log=Path(output).with_suffix('.log');log.parent.mkdir(parents=True,exist_ok=True)
        print(f'Starting {output}; runtime log {log}',flush=True)
        started=time.monotonic()
        with log.open('x') as stream: subprocess.run(command,check=True,stdout=stream,stderr=subprocess.STDOUT)
        print(f'Completed {output} in {time.monotonic()-started:.1f}s',flush=True)
    else: subprocess.run(command,check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',default='matrix')
    p.add_argument('--policies',nargs='+',default=['diffusiongemma','dream_vla','llada_v'])
    p.add_argument('--stages',nargs='+',choices=['benchmark','ablate','adapt','hidden'],default=['benchmark','ablate','adapt'])
    a=p.parse_args()
    for policy in a.policies:
        output=f'results/raw/{a.prefix}-{policy}-scenarios'
        if 'benchmark' in a.stages:
            execute('eval.benchmark',['--policy',policy,'--episodes','3','--ticks','8','--output',output],policy!='diffusiongemma')
        if 'ablate' in a.stages and policy!='diffusiongemma':
            execute('eval.ablate',['--policy',policy,'--episodes','3','--vision-mode',
                    'pad' if policy=='llada_v' else 'upstream','--include-scenarios',
                    '--output',f'results/raw/{a.prefix}-{policy}-ablations'],True)
        elif 'ablate' in a.stages:
            execute('eval.gemma_ablate',['--output',f'results/raw/{a.prefix}-{policy}-budgets'])
            for name,extra in [('generated',['--mode','generate','--steps','48']),
                               ('chunk4',['--chunk','4','--execute','2','--steps','4'])]:
                execute('eval.benchmark',['--policy',policy,'--scenarios','defend_the_center','--episodes','3',
                        '--output',f'results/raw/{a.prefix}-{policy}-{name}']+extra)
        if 'adapt' in a.stages:
            execute('training.train_action_head',['--policy',policy,'--evaluate','--vision-mode',
                'pad' if policy=='llada_v' else 'upstream','--output',f'results/raw/{a.prefix}-{policy}-head']+
                (['--evaluation-seed','200','--compare-frozen'] if policy=='diffusiongemma' else []),
                policy!='diffusiongemma')
        if 'hidden' in a.stages and policy!='diffusiongemma':
            execute('training.train_action_head',['--policy',policy,'--evaluate','--features','hidden',
                '--evaluation-seed','200','--compare-frozen',
                '--vision-mode','pad' if policy=='llada_v' else 'upstream',
                '--output',f'results/raw/{a.prefix}-{policy}-hidden-head']+
                (['--generation-check','--scenario-check'] if policy=='llada_v' else []),True)
    execute('eval.metrics',[])
    execute('eval.verify_evidence',[])
    execute('eval.plots',[])
