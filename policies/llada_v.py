"""LLaDA-V adapter using pinned official LLaVA class and same-position masks."""
import copy
from pathlib import Path
import re
import sys
import time
import torch
from PIL import Image
from .base import PolicyDecision, make_prompt, slot_ids, parse_action_label

MODEL = 'GSAI-ML/LLaDA-V'
REVISION = 'a10ba1790083e10e07cfcab6e7be93e1823f5792'


class LLaDAVPolicy:
    def __init__(self, mode='direct',steps=1,chunk=1,head=None,vision_mode='upstream',parse_mode='leading',**kwargs):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'external/LLaDA-V/train'))
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        from llava.model.language_model.llava_llada import LlavaLLaDAModelLM, LlavaLLaDAConfig
        from llava.model.multimodal_encoder.siglip_encoder import SigLipVisionTower, SigLipVisionModel
        from llava.mm_utils import process_images, tokenizer_image_token
        from llava.conversation import conv_templates
        self.process_images, self.image_tokenize, self.template = process_images, tokenizer_image_token, conv_templates['llava_llada']
        path = snapshot_download(MODEL, revision=REVISION)
        config = LlavaLLaDAConfig.from_pretrained(path)
        # The checkpoint contains the full trained vision tower. Initialize its
        # architecture without fetching a second, unpinned base vision checkpoint.
        original_loader = SigLipVisionTower.load_model
        def init_vision(tower, device_map=None):
            tower.vision_tower = SigLipVisionModel(tower.config)
            del tower.vision_tower.vision_model.encoder.layers[-1:]
            tower.vision_tower.vision_model.head = torch.nn.Identity()
            tower.is_loaded = True
        SigLipVisionTower.load_model = init_vision
        try:
            self.model, loading = LlavaLLaDAModelLM.from_pretrained(path, config=config,
                  torch_dtype=torch.bfloat16, device_map={'':'cuda:0'}, attn_implementation='sdpa',
                  output_loading_info=True)
        finally:
            SigLipVisionTower.load_model = original_loader
        if any(loading.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise RuntimeError(f'Incomplete checkpoint: {loading}')
        self.model.eval()
        if vision_mode == 'pad': self.model.config.image_aspect_ratio='pad'
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.image_processor = self.model.get_vision_tower().image_processor
        self.mode,self.steps,self.chunk = mode,steps,chunk
        self.parse_mode=parse_mode
        self.head = torch.load(head,map_location='cuda',weights_only=True) if head else None
        self.metadata = dict(model=MODEL,revision=REVISION,precision='bfloat16',
            parameters=sum(p.numel() for p in self.model.parameters()),readout='same_position_mask_slots',
            image_aspect_ratio=self.model.config.image_aspect_ratio,answer_parser=parse_mode,
            prompt_tokenizer='reused_pinned_instance')

    def reset(self,info):
        self.info = info
        self.slots = slot_ids(self.tokenizer,len(info['actions']))

    def prepare(self,observation,state,history):
        start=time.perf_counter()
        image = Image.fromarray(observation)
        images = self.process_images([image],self.image_processor,self.model.config)
        images = [im.to(device='cuda',dtype=torch.bfloat16) for im in images]
        torch.cuda.synchronize();image_ready=time.perf_counter()
        conv = copy.deepcopy(self.template)
        # Upstream get_prompt lazily calls AutoTokenizer.from_pretrained without
        # a revision when tokenizer is None. Reuse the already pinned instance;
        # otherwise every copied conversation reloads it on every decision.
        conv.tokenizer=self.tokenizer
        conv.append_message(conv.roles[0],'<image>\n'+make_prompt(self.info,state,history,self.chunk))
        conv.append_message(conv.roles[1],None)
        ids = self.image_tokenize(conv.get_prompt(),self.tokenizer,-200,return_tensors='pt').unsqueeze(0).cuda()
        torch.cuda.synchronize();text_ready=time.perf_counter()
        _,_,_,_,embeds,_ = self.model.prepare_inputs_labels_for_multimodal(
            ids,None,None,None,None,images,['image'],image_sizes=[image.size])
        torch.cuda.synchronize()
        self.last_preprocessing_breakdown=dict(image_transform_ms=(image_ready-start)*1000,
            prompt_ms=(text_ready-image_ready)*1000,vision_embedding_ms=(time.perf_counter()-text_ready)*1000)
        return embeds

    @torch.inference_mode()
    def act(self,observation,state,history):
        start = time.perf_counter()
        embeds = self.prepare(observation,state,history)
        torch.cuda.synchronize()
        pre_ms = (time.perf_counter()-start)*1000
        if self.mode=='generate':
            calls=[0]
            def count_forward(*_): calls[0]+=1
            hook=self.model.model.register_forward_hook(count_forward)
            try:
                out = self.model.generate_with_embeds(embeds,steps=self.steps,gen_length=16,block_length=16,
                    tokenizer=self.tokenizer,stopping_criteria=['<|eot_id|>'])
            finally: hook.remove()
            text = self.tokenizer.decode(out[0],skip_special_tokens=True)
            index = parse_action_label(text,len(self.slots),self.parse_mode)
            if index is not None:
                return PolicyDecision([self.info['actions'][index]],denoising_steps=calls[0],
                    metadata=dict(text=text,tokens_generated=len(out[0]),preprocessing_ms=pre_ms,invalid_output=False))
            decision = self.direct(embeds)
            decision.metadata.update(text=text,tokens_generated=len(out[0]),invalid_output=True,fallback='native_model_scores',
                                     generation_denoising_steps=calls[0],preprocessing_ms=pre_ms)
            decision.denoising_steps+=calls[0]
            return decision
        result = self.direct(embeds)
        result.metadata['preprocessing_ms'] = pre_ms
        result.metadata['preprocessing_breakdown_ms']=self.last_preprocessing_breakdown
        return result

    def direct(self,prefix):
        x = torch.full((1,self.chunk),126336,device='cuda',dtype=torch.long)
        committed = torch.zeros(self.chunk,device='cuda',dtype=torch.bool)
        committed_probs = torch.zeros(self.chunk,len(self.slots),device='cuda')
        trace = []
        for step in range(min(self.steps,self.chunk)):
            embeds = torch.cat([prefix,self.model.model.embed_tokens(x)],dim=1)
            h = self.model.model(inputs_embeds=embeds,use_cache=False,return_dict=True).last_hidden_state[:,-self.chunk:]
            self.last_features = h[0].float().cpu()
            selected = self.model.lm_head(h)[0,:,self.slots].float()
            if self.mode=='adapted':
                if self.head is None: raise ValueError('adapted mode requires --head')
                selected = (h[0].float()-self.head['mean'])/self.head['std'] @ self.head['weight'].T+self.head['bias']
            probs = selected.softmax(-1)
            trace.append(probs.cpu().tolist())
            remaining = (~committed).nonzero().flatten()
            count = max(1,(self.chunk+min(self.steps,self.chunk)-1)//min(self.steps,self.chunk))
            chosen = remaining[probs.max(-1).values[remaining].topk(min(count,len(remaining))).indices]
            x[0,chosen] = torch.tensor(self.slots,device='cuda')[probs.argmax(-1)[chosen]]
            committed[chosen] = True
            committed_probs[chosen] = probs[chosen]
            if bool(committed.all()): break
        actions = [self.info['actions'][self.slots.index(int(t))] for t in x[0]]
        return PolicyDecision(actions,committed_probs[0].cpu().tolist(),denoising_steps=len(trace),metadata=dict(
            tokens_generated=0,step_probabilities=trace,vision_reused_within_decision=True,invalid_output=False))
