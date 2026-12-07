"""Aggregate independent episodes, never treat adjacent decisions as replicates."""
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path
import numpy as np


def aggregate(root):
    groups = defaultdict(list)
    for path in Path(root).rglob('summary.json'):
        row = json.loads(path.read_text())
        if not row.get('complete'): continue
        if row.get('purpose','evaluation')!='evaluation': continue
        key = tuple(row.get(k) for k in ('policy','scenario','observation','mode','ticks','chunk','execute','requested_denoising_steps'))
        default_vision='anyres_max_4' if row['policy']=='llada_v' else 'default'
        key += (row['model'].get('image_aspect_ratio',default_vision),)
        key += (row['model'].get('answer_parser','strict') if row['mode']=='generate' else 'not_applicable',)
        # Repeated runs of the same seed are not extra independent episodes.
        key += (str(path.parent.parent),)
        key += (row.get('prompt_condition','original'),row.get('crosshair',False))
        key += (row.get('concurrency',1),)
        groups[key].append((row,path))
    output=[]
    rng=np.random.default_rng(42)
    for key,items in sorted(groups.items()):
        rewards=np.array([r['reward'] for r,_ in items])
        boot=rng.choice(rewards,size=(10000,len(rewards)),replace=True).mean(1)
        latency=[]
        invalid=0
        entropies=[];early_matches=[];generated=[];behavior=[];steps_used=[];preprocessing=[]
        action_prefixes=Counter()
        for _,path in items:
            seen=set()
            distance=0.;ammo_spent=0.;first_state=None
            for line in (path.parent/'steps.jsonl').read_text().splitlines():
                step=json.loads(line)
                before,after=step['state'],step['next_state']
                if first_state is None:
                    first_state=before;first_tick=step['tick_before']
                distance+=float(np.hypot(after['position_x']-before['position_x'],after['position_y']-before['position_y']))
                if before['selected_weapon']==after['selected_weapon']:
                    ammo_spent+=max(0.,before['selected_weapon_ammo']-after['selected_weapon_ammo'])
                if step['decision_index'] not in seen:
                    action_prefixes[' -> '.join(step['decision']['actions'][:key[6]])]+=1
                    latency.append(step['decision']['latency_ms'])
                    invalid+=int(step['decision']['metadata'].get('invalid_output',False))
                    probabilities=step['decision']['scores']
                    if probabilities is not None:
                        values=np.array(probabilities,dtype=float)
                        values=values/values.sum()
                        entropies.append(float(-(values*np.log(np.clip(values,1e-12,1))).sum()))
                    meta=step['decision']['metadata']
                    steps_used.append(step['decision']['denoising_steps'])
                    if 'preprocessing_ms' in meta:preprocessing.append(meta['preprocessing_ms'])
                    generated.append(meta.get('tokens_generated',0))
                    trace=meta.get('step_probabilities')
                    if trace and len(trace)>1:
                        from doom.env import SCENARIOS
                        legal=SCENARIOS[key[1]]['actions']
                        final=[legal.index(action) for action in step['decision']['actions']]
                        early_matches.extend((np.argmax(trace[0],axis=-1)==final).tolist())
                    seen.add(step['decision_index'])
            summary=json.loads(path.read_text());end=summary['final_state']
            # These bundled goal scenarios terminate alive on reaching their goal.
            goal_scenario=summary['scenario'] in ('my_way_home','deadly_corridor')
            behavior.append(dict(distance=distance,ammo_spent=ammo_spent,
                simulated_seconds=(step['tick_after']-first_tick)/35,
                damage_dealt=end['damagecount']-first_state['damagecount'],
                damage_taken=end['damage_taken']-first_state['damage_taken'],
                goal_success=int(end['health']>0 and summary['game_ticks']<2100) if goal_scenario else None))
        output.append(dict(zip(('policy','scenario','observation','mode','ticks','chunk','execute','steps','vision','parser','experiment','prompt_condition','crosshair','concurrency'),key))|
            dict(n=len(items),seeds=[r['seed'] for r,_ in items],reward_mean=float(rewards.mean()),
                 reward_std=float(rewards.std(ddof=1)) if len(rewards)>1 else None,
                 reward_bootstrap95=[float(x) for x in np.percentile(boot,[2.5,97.5])],
                 kills_mean=float(np.mean([r['final_state']['killcount'] for r,_ in items])),
                 kills_std=float(np.std([r['final_state']['killcount'] for r,_ in items],ddof=1)) if len(items)>1 else None,
                 survival_seconds_mean=float(np.mean([b['simulated_seconds'] for b in behavior])),
                 latency_ms={str(p):float(np.percentile(latency,p)) for p in (50,90,95)},
                 peak_cuda_bytes=max(r['peak_cuda_bytes'] or 0 for r,_ in items),
                 peak_device_used_bytes=max((r.get('peak_device_used_bytes') or 0 for r,_ in items)),
                 device_memory_attributable_to_policy=key[0] not in ('oracle','cycle'),
                 peak_process_tree_rss_bytes=max(r.get('peak_process_tree_rss_bytes',r['rss_bytes']) for r,_ in items),
                 effective_wall_policy_hz=float(np.mean([r['effective_wall_policy_hz'] for r,_ in items])),
                 decision_count=len(latency),invalid_generated_outputs=invalid,
                 invalid_generated_output_rate=invalid/len(latency),raw=[str(p) for _,p in items]))
        output[-1]['mean_action_score_entropy']=float(np.mean(entropies)) if entropies else None
        output[-1]['early_slot_argmax_agreement']=float(np.mean(early_matches)) if early_matches else None
        output[-1]['mean_generated_tokens']=float(np.mean(generated))
        output[-1]['prompt_tokenizer']=items[0][0]['model'].get('prompt_tokenizer',
            'upstream_lazy_reload' if key[0]=='llada_v' else 'standard')
        output[-1]['mean_denoising_steps_used']=float(np.mean(steps_used))
        output[-1]['chosen_execution_prefix_counts']=dict(action_prefixes)
        output[-1]['most_common_prefix_fraction']=max(action_prefixes.values())/sum(action_prefixes.values())
        output[-1]['model_preprocessing_ms']={str(p):float(np.percentile(preprocessing,p)) for p in (50,90,95)} if preprocessing else None
        output[-1]['invalid_action_rate']=0. # Illegal actions raise before execution; only complete episodes aggregate.
        output[-1]['distance_travelled_mean']=float(np.mean([b['distance'] for b in behavior]))
        output[-1]['ammo_spent_lower_bound_mean']=float(np.mean([b['ammo_spent'] for b in behavior]))
        output[-1]['damage_dealt_mean']=float(np.mean([b['damage_dealt'] for b in behavior]))
        output[-1]['damage_taken_mean']=float(np.mean([b['damage_taken'] for b in behavior]))
        ammo=sum(b['ammo_spent'] for b in behavior)
        output[-1]['damage_per_net_ammo_drop']=sum(b['damage_dealt'] for b in behavior)/ammo if ammo else None
        goals=[b['goal_success'] for b in behavior if b['goal_success'] is not None]
        output[-1]['goal_success_rate']=float(np.mean(goals)) if goals else None
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='results/raw');p.add_argument('--output',default='results/aggregate.json')
    args=p.parse_args();Path(args.output).write_text(json.dumps(aggregate(args.root),indent=2)+'\n')
    import hashlib
    training=[]
    for path in sorted(Path(args.root).rglob('training.json')):
        head=path.parent/'score_head.pt'
        training.append(dict(path=str(path),head_sha256=hashlib.sha256(head.read_bytes()).hexdigest(),
                             **json.loads(path.read_text())))
    Path(args.output).with_name('training_summary.json').write_text(json.dumps(training,indent=2)+'\n')
