"""Pixel-only full-view presence check before expensive/narrow aiming readout."""
import time
from .base import PolicyDecision
from .gemma_alignment import GemmaAlignmentPolicy


class PresenceGatedPolicy:
    def __init__(self,base):
        self.base=base
        self.gate=GemmaAlignmentPolicy(base,'presence',zoom=False)
        self.aim=GemmaAlignmentPolicy(base,'precision',zoom=True)
        self.metadata=dict(self.aim.metadata,presence_gate='full_frame_binary_v1',
            max_model_calls_per_decision=2,privileged_inputs=False)

    def set_noise_replicate(self,seed):
        self.base.set_noise_replicate(seed);self.metadata['noise_control']=self.base.metadata['noise_control']

    def reset(self,info):
        self.info=info;self.gate.reset(info);self.aim.reset(info)

    def act(self,observation,state,history):
        start=time.perf_counter()
        self.base.llm.collective_rpc('install_action_readout',args=(self.gate.ids,))
        gate=self.gate.act(observation,{},[])
        if gate.metadata['classification']=='absent':
            scores=[float(a=='WAIT') for a in self.info['actions']]
            result=PolicyDecision(['WAIT'],scores,denoising_steps=1,metadata=dict(
                classification='absent',option_probabilities=gate.metadata['option_probabilities'],
                gate=gate.metadata,model_calls=1,score_semantics='hard control decision after binary presence gate'))
        else:
            self.base.llm.collective_rpc('install_action_readout',args=(self.aim.ids,))
            result=self.aim.act(observation,{},[])
            result.metadata.update(gate=gate.metadata,model_calls=2)
        result.latency_ms=(time.perf_counter()-start)*1000
        return result
