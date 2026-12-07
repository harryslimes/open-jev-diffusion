"""Dream-VLA: native shifted mask-slot scoring with cached visual embeddings."""
import re
import time
import torch
from PIL import Image
from .base import PolicyDecision, make_prompt, slot_ids, parse_action_label

MODEL = 'Dream-org/Dream-VLA-7B'
REVISION = '0cd0e25c1771c5b468c74585b5cf35c4a4aa315c'


class DreamVLAPolicy:
    def __init__(self, mode='direct', steps=1, chunk=1, head=None, parse_mode='leading', **kwargs):
        from transformers import AutoModel, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True,
                     torch_dtype=torch.bfloat16, device_map={'':'cuda:0'}, attn_implementation='sdpa').eval()
        self.tokenizer = self.processor.tokenizer
        self.mode, self.steps, self.chunk = mode, steps, chunk
        self.capture_features=False
        self.parse_mode=parse_mode
        self.mask = self.tokenizer.mask_token_id
        if self.mask is None:
            self.mask = self.tokenizer.convert_tokens_to_ids('<|mask|>')
        self.head = torch.load(head, map_location='cuda', weights_only=True) if head else None
        self.metadata = dict(model=MODEL, revision=REVISION, precision='bfloat16',
                             parameters=sum(p.numel() for p in self.model.parameters()),
                             readout='shifted_mask_slots', mask_token=self.mask,answer_parser=parse_mode)

    def reset(self, info):
        self.info = info
        self.slots = slot_ids(self.tokenizer, len(info['actions']))

    def prepare(self, observation, state, history):
        prompt = make_prompt(self.info, state, history,self.chunk)
        messages = [{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # Bound image token cost identically for every Dream condition.
        return self.processor(text=[text], images=[Image.fromarray(observation).resize((320,240))],
                              return_tensors='pt').to('cuda', dtype=torch.bfloat16)

    @torch.inference_mode()
    def act(self, observation, state, history):
        begin = time.perf_counter()
        inputs = self.prepare(observation,state,history)
        torch.cuda.synchronize()
        pre_ms = (time.perf_counter()-begin)*1000
        if self.mode == 'generate':
            args = dict(inputs)
            ids = args.pop('input_ids')
            calls=[0]
            def count_forward(*_): calls[0]+=1
            hook=self.model.register_forward_hook(count_forward)
            try:
                out = self.model.diffusion_generate(ids, **args, max_new_tokens=16, steps=self.steps,
                          temperature=0., mask_token_id=self.mask, use_cache=False)
            finally: hook.remove()
            text = self.tokenizer.decode(out[0,ids.shape[1]:], skip_special_tokens=True)
            index = parse_action_label(text,len(self.slots),self.parse_mode)
            if index is not None:
                return PolicyDecision([self.info['actions'][index]], denoising_steps=calls[0],
                    metadata=dict(tokens_generated=16, text=text, preprocessing_ms=pre_ms, invalid_output=False))
            # Explicit safe fallback to model scoring, not a scripted policy.
            decision = self.direct(inputs)
            decision.metadata.update(text=text, invalid_output=True, fallback='native_model_scores', tokens_generated=16,
                                     generation_denoising_steps=calls[0],preprocessing_ms=pre_ms)
            decision.denoising_steps+=calls[0]
            return decision
        decision = self.direct(inputs)
        decision.metadata['preprocessing_ms'] = pre_ms
        return decision

    def direct(self, inputs):
        prefix = inputs['input_ids'].shape[1]
        x = torch.cat([inputs['input_ids'], torch.full((1,self.chunk),self.mask,device='cuda',dtype=torch.long)],dim=1)
        args = {k:v for k,v in inputs.items() if k not in ('input_ids','attention_mask')}
        embeds = None
        committed = torch.zeros(self.chunk,device='cuda',dtype=torch.bool)
        committed_probs = torch.zeros(self.chunk,len(self.slots),device='cuda')
        trajectory = []
        for step in range(min(self.steps,self.chunk)):
            model_inputs = self.model.prepare_inputs_for_generation(x, use_cache=False, inputs_embeds=embeds, **args)
            output = self.model(**model_inputs, output_hidden_states=self.mode=='adapted' or self.capture_features, num_logits_to_keep=self.chunk+1)
            if self.capture_features:
                self.last_features=output.hidden_states[-1][0,-self.chunk-1:-1].float().cpu()
            # Official Dream sampler aligns logits[i-1] to token[i].
            logits = output.logits[0,-self.chunk-1:-1].float()
            selected = logits[:,self.slots]
            if self.mode == 'adapted':
                if self.head is None:
                    raise ValueError('adapted mode requires --head')
                features = output.hidden_states[-1][0,-self.chunk-1:-1].float()
                self.last_features = features.detach().cpu()
                selected = (features-self.head['mean'])/self.head['std'] @ self.head['weight'].T+self.head['bias']
            probs = selected.softmax(-1)
            trajectory.append(probs.detach().cpu().tolist())
            choices = probs.argmax(-1)
            remaining = (~committed).nonzero().flatten()
            count = max(1, (self.chunk+min(self.steps,self.chunk)-1)//min(self.steps,self.chunk))
            chosen = remaining[probs.max(-1).values[remaining].topk(min(count,len(remaining))).indices]
            x[0,prefix+chosen] = torch.tensor(self.slots,device='cuda')[choices[chosen]]
            committed[chosen] = True
            committed_probs[chosen] = probs[chosen]
            if embeds is None:
                embeds = output.inputs_embeds.clone()
            embeds[:,prefix:] = self.model.get_input_embeddings()(x[:,prefix:])
            if bool(committed.all()): break
        actions = [self.info['actions'][self.slots.index(int(t))] for t in x[0,prefix:]]
        return PolicyDecision(actions, committed_probs[0].cpu().tolist(), denoising_steps=len(trajectory),
             metadata=dict(tokens_generated=0, action_slots=self.chunk, step_probabilities=trajectory,
                           vision_reused_within_decision=True, invalid_output=False))
