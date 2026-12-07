"""Persistent, serial frame diagnostics. No GEPA, no external model calls.

JSON jobs in OUTPUT/requests can be added without reloading weights. The worker
exits on OUTPUT/STOP or after --idle-seconds without a new job. Metrics are
separate for firing, missed opportunities, wrong-way turns and legal mass.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
from PIL import Image
from doom.combat import ACTIONS
from doom.crosshair import add_crosshair
from policies.diffusiongemma import DiffusionGemmaPolicy
from policies.base import parse_action_label

PERCEPTION=['absent','left','fire','right']
DESCRIPTIONS={'absent':'no living enemy visible','left':'enemy to the LEFT of the screen centre',
              'fire':'enemy aligned with the screen centre','right':'enemy to the RIGHT of the screen centre'}


def options_for(kind,variant):
    options=list(['absent','present'] if kind=='presence' else ['absent','left','near_left','fire','near_right','right'] if kind in ('precision','verified') else PERCEPTION if kind=='perception' else ACTIONS)
    if variant=='rotate':options=options[len(options)//2:]+options[:len(options)//2]
    elif variant=='reverse':options=options[::-1]
    labels=list('UVWXYZ'[:len(options)] if variant=='relabel' else 'ABCDEF'[:len(options)])
    return options,labels


def prompt_for(kind,options,labels,instruction=None):
    if kind=='presence':
        task=('Is a living enemy creature actually visible in this Doom screenshot? '
              'Look for an identifiable creature body, not just a mark near the crosshair. '
              'Bullet holes, blood splashes, wall textures, smoke, muzzle flashes and the player weapon are NOT enemies. '
              'An empty view after a kill contains no visible enemy even if blood or impact marks remain.')
        choices=[{'absent':'NO living enemy visible; only scenery, weapon or residual effects',
                  'present':'YES, a living enemy creature is visibly identifiable'}[x] for x in options]
    elif kind in ('precision','verified'):
        task=('Locate the living enemy torso relative to the exact white crosshair intersection. Ignore the gun. '
              'Aligned means the crosshair intersection is inside the middle third of the torso, not merely near the enemy or touching its edge. '
              'If the torso centre is to one side, report that side even when the enemy is close to the crosshair.')
        descriptions={'absent':'no living enemy visible','left':'torso centre clearly LEFT of crosshair',
            'near_left':'torso centre slightly LEFT of crosshair; fine left adjustment needed',
            'fire':'crosshair precisely aligned inside the central torso',
            'near_right':'torso centre slightly RIGHT of crosshair; fine right adjustment needed',
            'right':'torso centre clearly RIGHT of crosshair'}
        choices=[descriptions[x] for x in options]
        if kind=='verified':
            task=('First verify that a living creature body is visible. Bullet holes, blood, smoke, muzzle flashes and wall textures are not enemies. '
                  'If only such effects remain after a kill, choose no living enemy visible. '+task)
    elif kind=='perception':
        task='Describe the living enemy in this Doom screenshot relative to the vertical screen centre. Ignore the gun. Do not choose a game action.'
        choices=[DESCRIPTIONS[x] for x in options]
    else:
        task=instruction or ('Choose the next Doom control. Shoot when a living enemy is aligned with the centre of the screen. '
            'Turn left or right toward an off-centre enemy. Do not shoot empty space. Small turns are 6 degrees; large turns are 30 degrees.')
        choices=[x.replace('_',' ').lower() for x in options]
    return task+'\n'+'\n'.join(f'{label}: {choice}' for label,choice in zip(labels,choices))+'\nReturn only the uppercase option letter.'


def metrics(rows,kind):
    def good(r):
        if r['label']=='present':return r['chosen']!='absent'
        if kind=='presence':return r['chosen']==('absent' if r['label']=='absent' else 'present')
        return r['chosen'].replace('near_','')==r['label'] if kind in ('perception','precision','verified') else r['chosen'] in r['acceptable_actions']
    result=dict(n=len(rows),accuracy=float(np.mean([good(r) for r in rows])),
        median_ms=float(np.median([r['latency_ms'] for r in rows])),
        p95_ms=float(np.percentile([r['latency_ms'] for r in rows],95)),
        median_legal_mass=float(np.median([r['legal_mass'] for r in rows])),
        valid_generated_fraction=float(np.mean([r['generated_choice'] is not None for r in rows])))
    for label in ('fire','left','right','absent','present'):
        group=[r for r in rows if r['label']==label]
        result[label]=dict(n=len(group),accuracy=float(np.mean([good(r) for r in group])) if group else None)
    if kind=='control':
        negatives=[r for r in rows if r['label']!='fire'];positives=[r for r in rows if r['label']=='fire']
        turns=[r for r in rows if r['label'] in ('left','right')]
        result.update(false_fire_rate=sum(r['chosen']=='SHOOT' for r in negatives)/max(1,len(negatives)),
            missed_fire_rate=sum(r['chosen']!='SHOOT' for r in positives)/max(1,len(positives)),
            wrong_way_turn_rate=sum(r['chosen'].startswith('TURN_'+('RIGHT' if r['label']=='left' else 'LEFT')) for r in turns)/max(1,len(turns)))
    return result


def run_job(base,corpus,root,name,job,canvas):
    split=job.get('split','development');limit=job.get('limit',32)
    examples=[json.loads(s) for s in (corpus/'frames.jsonl').read_text().splitlines()]
    examples=[r for r in examples if r['split']==split][:limit]
    if not examples:raise ValueError('Empty split')
    # Images are loaded once, not re-read for every configuration.
    frames={r['id']:np.array(Image.open(corpus/r['frame']).convert('RGB')) for r in examples}
    dest=root/name;dest.mkdir(exist_ok=False);summary={};all_rows=[]
    started=time.perf_counter()
    for config in job['configs']:
        kind=config.get('kind','control');variant=config.get('variant','identity');steps=config.get('steps',1)
        options,labels=options_for(kind,variant)
        ids=[base.tokenizer.encode(x,add_special_tokens=False) for x in labels]
        if any(len(x)!=1 for x in ids):raise ValueError('Non-single-token labels')
        ids=[x[0] for x in ids]
        base.llm.collective_rpc('set_step_budget',args=(1,steps+2))
        base.set_noise_replicate(config.get('seed',11))
        base.llm.collective_rpc('set_step_budget',args=(steps,steps+2))
        base.llm.collective_rpc('install_action_readout',args=(ids,))
        instruction=prompt_for(kind,options,labels,config.get('instruction'));rows=[]
        for r in examples:
            frame=frames[r['id']]
            if config.get('crosshair'):frame=add_crosshair(frame)
            if config.get('zoom'):frame=np.array(Image.fromarray(frame[120:360,160:480]).resize((640,480)))
            if config.get('blank'):frame=np.full_like(frame,127)
            picture=Image.fromarray(frame)
            messages=[dict(role='user',content=[dict(type='image',image=picture),dict(type='text',text=instruction)])]
            text=base.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            if steps>1:base.llm.collective_rpc('seed_runtime_rng',args=(config.get('seed',11),))
            mark=time.perf_counter()
            request=dict(prompt=text,multi_modal_data={'image':picture})
            if 'image_tokens' in config:request['mm_processor_kwargs']={'max_soft_tokens':config['image_tokens']}
            output=base.llm.generate([request],
                base.SamplingParams(max_tokens=canvas,logprobs=len(ids),ignore_eos=canvas==1),use_tqdm=False)[0].outputs[0]
            elapsed=(time.perf_counter()-mark)*1000
            if not output.logprobs:raise RuntimeError('No first-position scores')
            raw=np.array([output.logprobs[0][token].logprob for token in ids]);scores=np.exp(raw-raw.max());scores/=scores.sum()
            generated=output.text.strip();parsed=options[labels.index(generated)] if generated in labels else None
            row=dict(id=r['id'],episode_group=r['episode_group'],label=r['label'],acceptable_actions=r['acceptable_actions'],
                chosen=options[int(scores.argmax())],scores=dict(zip(options,scores.tolist())),legal_mass=float(np.exp(raw).sum()),
                generated_text=output.text,generated_choice=parsed,generated_tokens=len(output.token_ids),latency_ms=elapsed,
                model_frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),config=config['name'])
            rows.append(row);all_rows.append(row)
        summary[config['name']]=metrics(rows,kind)
        (dest/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in all_rows))
        (dest/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(dict(job=name,config=config['name'],**summary[config['name']])),flush=True)
    (dest/'complete.json').write_text(json.dumps(dict(seconds=time.perf_counter()-started,job=job,
        model=base.metadata,canvas=canvas,corpus_manifest_sha256=hashlib.sha256((corpus/'frames.jsonl').read_bytes()).hexdigest()),indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--corpus',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--canvas',type=int,default=1);p.add_argument('--idle-seconds',type=int,default=600)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);(a.output/'requests').mkdir(exist_ok=True)
    base=DiffusionGemmaPolicy(steps=1,chunk=a.canvas,max_num_seqs=1,moe_backend='flashinfer_cutlass',deterministic_moe=True)
    (a.output/'ready.json').write_text(json.dumps(base.metadata));last=time.monotonic()
    while not (a.output/'STOP').exists():
        pending=[f for f in sorted((a.output/'requests').glob('*.json')) if not (a.output/f.stem).exists()]
        for f in pending:
            try:
                job=json.loads(f.read_text())
                if job.get('type')=='aim_live':
                    from eval.aim_live import run_job as live_job
                    live_job(base,a.output,f.stem,job)
                else:run_job(base,a.corpus,a.output,f.stem,job,a.canvas)
            except Exception:
                (a.output/'failure.txt').write_text(traceback.format_exc());raise
            last=time.monotonic()
        if time.monotonic()-last>a.idle_seconds:break
        time.sleep(1)


if __name__=='__main__':main()
