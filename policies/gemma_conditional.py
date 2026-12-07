"""Reuse target confirmation for bounded aiming turns; verify every shot."""
import time
from .gemma_presence import PresenceGatedPolicy
from .base import PolicyDecision


class ConditionalPresencePolicy(PresenceGatedPolicy):
    def __init__(self,base,max_aim_only=3):
        super().__init__(base)
        if not 1<=max_aim_only<=3:raise ValueError('Only bounded 1–3 turn reuse supported')
        self.max_aim_only=max_aim_only;self.remaining=0
        self.metadata.update(presence_schedule='acquisition, before every shot, after shot, and every 3 aiming turns',
            max_aim_only=max_aim_only,privileged_inputs=False)

    def reset(self,info):
        super().reset(info);self.remaining=0

    def act(self,observation,state,history):
        if self.remaining==0:
            result=super().act(observation,{},[])
            label=result.metadata['classification']
            self.remaining=self.max_aim_only if label in ('left','near_left','near_right','right') else 0
            result.metadata.update(presence_reused=False,aim_only_remaining=self.remaining)
            return result
        start=time.perf_counter();self.remaining-=1
        self.base.llm.collective_rpc('install_action_readout',args=(self.aim.ids,))
        result=self.aim.act(observation,{},[])
        result.metadata.update(model_calls=1,presence_reused=True)
        label=result.metadata['classification']
        if label=='fire':
            # Never fire solely on a stale presence confirmation.
            self.base.llm.collective_rpc('install_action_readout',args=(self.gate.ids,))
            gate=self.gate.act(observation,{},[])
            if gate.metadata['classification']=='absent':
                result=PolicyDecision(['WAIT'],[float(a=='WAIT') for a in self.info['actions']],
                    denoising_steps=1,metadata=dict(classification='absent',shot_veto=True))
            result.metadata.update(gate=gate.metadata,model_calls=2,presence_reused=False,pre_shot_check=True)
            self.remaining=0
        elif label=='absent':self.remaining=0
        result.metadata['aim_only_remaining']=self.remaining
        result.latency_ms=(time.perf_counter()-start)*1000
        return result
