"""Fit a small calibrated score head on whole-episode splits.

Only model action scores are features. Teacher's privileged state is never
passed to a pixels-only student. Test seeds 100+ are excluded from training.
"""
import argparse
import importlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from doom.env import SCENARIOS
from eval.run_episode import REGISTRY,write_json
from training.datasets import split_episodes,transitions


def fit(features,labels,validation_features,validation_labels):
    original_threads=torch.get_num_threads()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    x=torch.tensor(features,dtype=torch.float32)
    y=torch.tensor(labels,dtype=torch.long)
    xv=torch.tensor(validation_features,dtype=torch.float32)
    yv=torch.tensor(validation_labels,dtype=torch.long)
    mean=x.mean(0);std=x.std(0).clamp_min(.01)
    x=(x-mean)/std;xv=(xv-mean)/std
    head=torch.nn.Linear(x.shape[1],3)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.02,weight_decay=.01)
    best_loss=float('inf');best=None
    for _ in range(300):
        loss=torch.nn.functional.cross_entropy(head(x),y)
        optimizer.zero_grad();loss.backward();optimizer.step()
        with torch.no_grad():
            vloss=torch.nn.functional.cross_entropy(head(xv),yv).item()
        if vloss<best_loss:
            best_loss=vloss;best={k:v.detach().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(best)
    result=dict(mean=mean,std=std,**best),dict(validation_cross_entropy=best_loss,
        validation_accuracy=float((head(xv).argmax(-1)==yv).float().mean()),trainable_parameters=sum(p.numel() for p in head.parameters()))
    torch.set_num_threads(original_threads)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--policy',required=True,choices=['dream_vla','llada_v','diffusiongemma'])
    p.add_argument('--data',default='results/raw/teacher-train');p.add_argument('--output',required=True,type=Path)
    p.add_argument('--frames-per-episode',type=int,default=40)
    p.add_argument('--evaluate',action='store_true',help='Run three held-out live combat episodes using the loaded backbone')
    p.add_argument('--features',choices=['scores','hidden'],default='scores')
    p.add_argument('--generation-check',action='store_true',help='Also test leading-line generation on held-out live episodes')
    p.add_argument('--evaluation-seed',type=int,default=100)
    p.add_argument('--compare-frozen',action='store_true')
    p.add_argument('--scenario-check',action='store_true',help='Benchmark the frozen optimized adapter on navigation and corridor')
    p.add_argument('--vision-mode',default='upstream',choices=['upstream','pad']);a=p.parse_args()
    if a.features=='hidden' and a.policy=='diffusiongemma':
        p.error('Gemma worker hidden features are not exposed; use scores')
    if a.generation_check and a.policy=='diffusiongemma':
        p.error('Gemma generation requires a separately constructed canvas; use eval.benchmark')
    if a.evaluation_seed<100 or (a.compare_frozen and not a.evaluate):
        p.error('Use evaluation seeds >=100; --compare-frozen requires --evaluate')
    a.output.mkdir(parents=True,exist_ok=False)
    train,val=split_episodes(a.data,{6,7})
    for folder in train+val:
        if json.loads((folder/'summary.json').read_text())['seed']>=100:
            raise ValueError('Evaluation seeds cannot train the head')
    module,cls=REGISTRY[a.policy];policy=getattr(importlib.import_module(module),cls)(mode='direct',vision_mode=a.vision_mode)
    policy.capture_features=a.features=='hidden'
    if hasattr(policy,'model'):
        policy.model.requires_grad_(False)
    info=dict(SCENARIOS['defend_the_center'],scenario='defend_the_center',ticks=4)
    policy.reset(info)
    start=time.perf_counter();features=[];labels=[];validation_features=[];validation_labels=[];frozen_predictions=[]
    with (a.output/'features.jsonl').open('w',buffering=1) as log:
        for folder in train+val:
            rows=list(transitions(folder))
            indices=np.linspace(0,len(rows)-1,min(len(rows),a.frames_per_episode),dtype=int)
            for index in indices:
                row=rows[index];image=np.array(Image.open(row['image']).convert('RGB'))
                decision=policy.act(image,{},row['history'])
                scores=(policy.last_features[0].tolist() if a.features=='hidden' else
                        np.log(np.clip(decision.scores,1e-12,1)).tolist())
                label=info['actions'].index(row['action'])
                (features if folder in train else validation_features).append(scores)
                (labels if folder in train else validation_labels).append(label)
                if folder in val:frozen_predictions.append(int(np.argmax(decision.scores)))
                log.write(json.dumps(dict(episode=str(folder),step=row['step'],features=scores,label=label,
                                          preprocessing_breakdown=decision.metadata.get('preprocessing_breakdown_ms'),
                                          split='train' if folder in train else 'validation'))+'\n')
            print(f'Extracted {folder}',flush=True)
    extraction_seconds=time.perf_counter()-start
    fit_start=time.perf_counter()
    head,metrics=fit(features,labels,validation_features,validation_labels)
    head['feature_kind']=a.features
    majority=int(np.bincount(labels,minlength=3).argmax())
    metrics['validation_majority_class_accuracy']=float(np.mean(np.array(validation_labels)==majority))
    metrics['validation_frozen_score_accuracy']=float(np.mean(np.array(frozen_predictions)==validation_labels))
    volume=[]
    for fraction in (.25,.5,1.):
        indices=np.linspace(0,len(features)-1,max(3,int(len(features)*fraction)),dtype=int)
        _,measure=fit([features[i] for i in indices],[labels[i] for i in indices],validation_features,validation_labels)
        volume.append(dict(train_frames=len(indices),**measure))
    torch.save(head,a.output/'score_head.pt')
    write_json(a.output/'training.json',dict(model=policy.metadata,train_episodes=[str(p) for p in train],
        validation_episodes=[str(p) for p in val],train_frames=len(features),validation_frames=len(validation_features),
        elapsed_seconds=time.perf_counter()-start,feature_extraction_seconds=extraction_seconds,
        head_fitting_seconds=time.perf_counter()-fit_start,head_training_device='cpu',
        student_observation='pixels',teacher='privileged_labels_oracle',
        evaluation_seeds=list(range(a.evaluation_seed,a.evaluation_seed+3)),
        adaptation=f'linear_head_on_{a.features}',performance_vs_data_volume=volume,**metrics))
    if a.evaluate:
        from types import SimpleNamespace
        from policies.calibrated import CalibratedPolicy
        from eval.run_episode import run
        adapted=CalibratedPolicy(policy,a.output/'score_head.pt')
        args=SimpleNamespace(policy=a.policy,scenario='defend_the_center',observation='pixels',
                             mode='adapted',steps=1,chunk=1,execute=1,ticks=4)
        if a.compare_frozen:
            args.mode='direct'
            for seed in range(a.evaluation_seed,a.evaluation_seed+3):
                folder=a.output/f'frozen-{seed}';folder.mkdir()
                run(policy,args,seed,folder)
            args.mode='adapted'
        for seed in range(a.evaluation_seed,a.evaluation_seed+3):
            folder=a.output/f'evaluation-{seed}';folder.mkdir()
            run(adapted,args,seed,folder)
    if a.generation_check:
        from types import SimpleNamespace
        from eval.run_episode import run
        policy.mode='generate';policy.steps=4
        args=SimpleNamespace(policy=a.policy,scenario='defend_the_center',observation='pixels',
                             mode='generate',steps=4,chunk=1,execute=1,ticks=4)
        for seed in (100,101,102):
            folder=a.output/f'generated-leading-{seed}';folder.mkdir()
            run(policy,args,seed,folder)
    if a.scenario_check:
        from types import SimpleNamespace
        from eval.run_episode import run
        policy.mode='direct';policy.steps=1
        for scenario in ('my_way_home','deadly_corridor'):
            args=SimpleNamespace(policy=a.policy,scenario=scenario,observation='pixels',
                                 mode='direct',steps=1,chunk=1,execute=1,ticks=8)
            for seed in (100,101,102):
                folder=a.output/f'optimized-{scenario}-{seed}';folder.mkdir()
                run(policy,args,seed,folder)


if __name__=='__main__': main()
