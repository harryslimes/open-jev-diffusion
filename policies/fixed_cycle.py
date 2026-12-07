"""Mechanism control extracted from exploratory LLaDA chunk outputs, not a model."""
from .base import PolicyDecision


class FixedCyclePolicy:
    metadata=dict(model='fixed_shoot_right_cycle',observation='ignored',
        provenance='182/182 exploratory LLaDA chunk4/execute2 decisions had this pair')

    def __init__(self,**kwargs):pass

    def reset(self,info):
        if info['scenario']!='defend_the_center':raise ValueError('Combat-only mechanism control')

    def act(self,observation,state,history):
        return PolicyDecision(['SHOOT','TURN_RIGHT'],metadata=dict(tokens_generated=0,scripted=True))
