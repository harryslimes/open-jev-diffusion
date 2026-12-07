"""Frozen frame-tested perception/control readout for serial live evaluation."""
import time
import numpy as np
from PIL import Image
from .base import PolicyDecision
from eval.frame_lab import options_for, prompt_for


class GemmaAlignmentPolicy:
    def __init__(self, base, kind, zoom=False):
        self.base=base;self.kind=kind;self.zoom=zoom
        self.options,self.labels=options_for(kind,'identity')
        self.ids=[base.tokenizer.encode(x,add_special_tokens=False) for x in self.labels]
        if any(len(x)!=1 for x in self.ids):raise ValueError('Non-single-token option')
        self.ids=[x[0] for x in self.ids]
        self.metadata=dict(base.metadata,controller='frame-v1-'+kind,image_max_soft_tokens=560,
            history_used=False,state_used=False,absent_action='WAIT',canvas_length=32,zoom=zoom)

    def set_noise_replicate(self, seed):
        self.base.set_noise_replicate(seed)
        self.metadata['noise_control']=self.base.metadata['noise_control']

    def reset(self, info):
        self.info=info
        self.base.llm.collective_rpc('install_action_readout',args=(self.ids,))

    def act_batch(self, observations, states, histories):
        if len(observations)!=1:raise ValueError('Serial validated inference only')
        return [self.act(observations[0],states[0],histories[0])]

    def act(self, observation, state, history):
        start=time.perf_counter();picture=Image.fromarray(observation)
        if self.zoom:picture=picture.crop((160,120,480,360)).resize((640,480))
        messages=[dict(role='user',content=[dict(type='image',image=picture),
            dict(type='text',text=prompt_for(self.kind,self.options,self.labels))])]
        prompt=self.base.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        out=self.base.llm.generate([dict(prompt=prompt,multi_modal_data={'image':picture},
            mm_processor_kwargs={'max_soft_tokens':560})],
            self.base.SamplingParams(max_tokens=32,logprobs=len(self.ids),ignore_eos=False),use_tqdm=False)[0].outputs[0]
        raw=np.array([out.logprobs[0][i].logprob for i in self.ids]);p=np.exp(raw-raw.max());p/=p.sum()
        mapping={'absent':'WAIT','present':'WAIT','left':'TURN_LEFT_SMALL','near_left':'TURN_LEFT_SMALL',
            'fire':'SHOOT','near_right':'TURN_RIGHT_SMALL','right':'TURN_RIGHT_SMALL'}
        scores=np.zeros(len(self.info['actions']))
        for option,prob in zip(self.options,p):
            action=mapping[option] if self.kind in ('perception','precision','verified','presence') else option
            scores[self.info['actions'].index(action)]+=prob
        return PolicyDecision([self.info['actions'][int(scores.argmax())]],scores.tolist(),
            (time.perf_counter()-start)*1000,1,dict(classification=self.options[int(p.argmax())],
            option_probabilities=dict(zip(self.options,p.tolist())),legal_mass=float(np.exp(raw).sum()),
            generated_text=out.text,tokens_generated=len(out.token_ids),
            invalid_generated_answer=out.text.strip() not in self.labels))
