"""Text-only diffusion readout: three batched typed decisions, no JSON parsing."""
from dataclasses import asdict
import json
import time
import numpy as np
from .base import PolicyDecision,slot_ids
from doom.joint_actions import JointAction,MOVES,TURNS


class GemmaTextJointPolicy:
    def __init__(self,base,config):
        self.base=base;self.config=config;self.ids=slot_ids(base.tokenizer,7)
        self.questions=[('move',MOVES),('turn',TURNS),('fire',[False,True])]
        self.metadata=dict(base.metadata,controller=config['name'],observation='privileged_text_visible_plus_memory',
            images_used=False,readout=config['readout'],shared_prefill=False,channels=3,
            probabilities_calibrated=False)

    def reset(self,info=None):
        self.base.llm.collective_rpc('install_action_readout',args=(self.ids,))

    def act(self,observation,state,history):
        if observation is not None:raise ValueError('Text controller must not receive images')
        start=time.perf_counter();requests=[]
        report=json.dumps(state,separators=(',',':'))
        for name,options in self.questions:
            descriptions=[('hold fire' if x is False else 'fire one shot') if name=='fire' else
                (f'turn {x} degrees total' if name=='turn' else x) for x in options]
            text=self.config['prompt']+'\nSITUATION REPORT:\n'+report+'\nChoose '+name+':\n'+ '\n'.join(f'{chr(65+i)}: {x}' for i,x in enumerate(descriptions))
            prompt=self.base.tokenizer.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            requests.append(dict(prompt=prompt))
        results=self.base.llm.generate(requests,self.base.SamplingParams(max_tokens=1,ignore_eos=True,logprobs=7),use_tqdm=False)
        if len(results)!=3:raise RuntimeError('Missing decision channels')
        chosen={};scores={};raw_text=[];token_counts=[]
        for result,(name,options) in zip(results,self.questions):
            out=result.outputs[0];lp=out.logprobs[0]
            raw=np.array([lp[i].logprob for i in self.ids[:len(options)]])
            if not np.isfinite(raw).all():raise RuntimeError('Non-finite channel scores')
            probabilities=np.exp(raw-raw.max());probabilities/=probabilities.sum()
            chosen[name]=options[int(probabilities.argmax())]
            scores[name]=dict(zip(map(str,options),probabilities.tolist()))
            raw_text.append(out.text);token_counts.append(len(out.token_ids))
        joint=JointAction(chosen['move'],chosen['turn'],chosen['fire'])
        return PolicyDecision([json.dumps(asdict(joint),sort_keys=True)],latency_ms=(time.perf_counter()-start)*1000,
            denoising_steps=1,metadata=dict(joint=asdict(joint),channel_probabilities=scores,
                model_requests=3,generate_calls=1,tokens_generated=sum(token_counts),raw_sampled_text=raw_text,
                decision_source='argmax legal-option logprobs; sampled text not parsed',prompt_tokens=[len(r.prompt_token_ids) for r in results]))
