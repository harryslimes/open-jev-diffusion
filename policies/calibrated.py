"""Apply a trained action-score head without modifying the frozen backbone."""
import numpy as np
import torch
import hashlib
import json
from pathlib import Path


class CalibratedPolicy:
    def __init__(self,base,head):
        self.base=base
        provenance=Path(head).with_name('training.json')
        if not provenance.exists():
            raise ValueError('Keep training.json beside the head so its model identity can be checked')
        trained_model=json.loads(provenance.read_text())['model']
        if any(trained_model.get(k)!=base.metadata.get(k) for k in ('model','revision')):
            raise ValueError('Head and backbone model/revision do not match')
        self.head=torch.load(head,map_location='cpu',weights_only=True)
        self.feature_kind=self.head.get('feature_kind','scores')
        if self.feature_kind=='hidden':base.capture_features=True
        self.metadata=dict(base.metadata,adaptation=f'linear_{self.feature_kind}_head',head=str(head),
                           head_sha256=hashlib.sha256(Path(head).read_bytes()).hexdigest())

    def reset(self,info):
        if info['actions']!=['TURN_LEFT','TURN_RIGHT','SHOOT']:
            raise ValueError('This score head was trained only for the three combat actions')
        self.info=info;self.base.reset(info)

    def act(self,observation,state,history):
        decision=self.base.act(observation,state,history)
        x=(self.base.last_features[0].float() if self.feature_kind=='hidden' else
           torch.tensor(np.log(np.clip(decision.scores,1e-12,1)),dtype=torch.float32))
        z=(x-self.head['mean'])/self.head['std']
        probs=(z@self.head['weight'].T+self.head['bias']).softmax(-1)
        decision.metadata['original_scores']=decision.scores
        decision.metadata['adaptation']=f'linear_{self.feature_kind}_head'
        decision.scores=probs.tolist()
        decision.actions=[self.info['actions'][int(probs.argmax())]]
        return decision
