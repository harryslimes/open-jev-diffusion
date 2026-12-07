"""vLLM short-canvas diffusion scoring using the cached NVIDIA NVFP4 release."""
import re
import os
import time
import numpy as np
from PIL import Image
from .base import PolicyDecision, make_prompt, slot_ids, parse_action_label

MODEL = 'nvidia/diffusiongemma-26B-A4B-it-NVFP4'
REVISION = '2ea837236295d617ac27f8c17d61228081932c40'


class DiffusionGemmaPolicy:
    def __init__(self,mode='direct',steps=1,chunk=1,parse_mode='leading',max_num_seqs=1,moe_backend='auto',deterministic_moe=False,enforce_eager=True,compilation_config=None,profiler_config=None,**kwargs):
        os.environ['VLLM_USE_V2_MODEL_RUNNER']='1'
        os.environ['VLLM_WSL2_ENABLE_PIN_MEMORY']='1'
        if deterministic_moe and moe_backend!='flashinfer_cutlass':
            raise ValueError('Deterministic finalize requires explicit flashinfer_cutlass backend')
        os.environ['DOOM_DETERMINISTIC_MOE']='1' if deterministic_moe else '0'
        from vllm import LLM, SamplingParams
        self.SamplingParams = SamplingParams
        self.mode,self.steps,self.chunk = mode,steps,chunk
        self._generation_active=False
        self.parse_mode=parse_mode
        self.llm = LLM(model=MODEL,revision=REVISION,tokenizer_revision=REVISION,
            dtype='bfloat16',gpu_memory_utilization=.85,kv_cache_memory_bytes=1024**3,
            max_model_len=2048,max_num_seqs=max_num_seqs,
            enforce_eager=enforce_eager, enable_prefix_caching=False,
            **({'compilation_config':compilation_config} if compilation_config is not None else {}),
            **({'profiler_config':profiler_config} if profiler_config is not None else {}),
            kernel_config={'moe_backend':moe_backend},
            worker_cls='policies.gemma_worker.DoomGPUWorker',
            diffusion_config=dict(canvas_length=chunk if mode!='generate' else 32,max_denoising_steps=steps),
            max_logprobs=-1,limit_mm_per_prompt={'image':1,'video':0}, attention_backend='TRITON_ATTN',
            mm_processor_kwargs={'max_soft_tokens':280},generation_config='vllm',seed=0,
            override_generation_config={'stability_threshold':steps+1})
        actual_budget=self.llm.collective_rpc('set_step_budget',args=(steps,steps+2))[0]
        self.tokenizer = self.llm.get_tokenizer()
        self.metadata = dict(model=MODEL,revision=REVISION,precision='NVFP4',
            enforce_eager=enforce_eager,compilation_config=compilation_config,
            answer_parser=parse_mode,moe_backend_requested=moe_backend,deterministic_moe_finalize=deterministic_moe,
            kv_cache_dtype='fp8_e4m3',kv_scale_source='checkpoint auto fallback scale 1.0',
            kv_cache_memory_bytes=1024**3,memory_policy='explicit_KV_quota_overrides_utilization',
            attention_backend='TRITON_ATTN',image_max_soft_tokens=280,
            readout='converged_canvas_option_logprobs',total_parameters_nominal=26_000_000_000,
            active_parameters_nominal=4_000_000_000,canvas_length=chunk if mode!='generate' else 32,
            forced_step_budget=True,worker_budget=actual_budget,
            requested_generation_stability_threshold=steps+1,max_num_seqs=max_num_seqs)

    def act_batch(self, observations, states, histories):
        """One shared-model call; each item retains its own screenshot/history.

        All requests use the same controller/action schema and denoising budget.
        Latency is full batch service latency, never divided by batch size.
        """
        if self.mode!='direct' or self.chunk!=1:
            raise ValueError('Batching currently supports one-slot native decisions only')
        if not (len(observations)==len(states)==len(histories)) or not observations:
            raise ValueError('Nonempty aligned batches required')
        begin=time.perf_counter();inputs=[]
        for observation,state,history in zip(observations,states,histories):
            picture=Image.fromarray(observation)
            messages=[{'role':'user','content':[{'type':'image','image':picture},
                {'type':'text','text':make_prompt(self.info,state,history,1)}]}]
            prompt=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            inputs.append(dict(prompt=prompt,multi_modal_data={'image':picture}))
        pre_ms=(time.perf_counter()-begin)*1000
        params=self.SamplingParams(max_tokens=1,logprobs=len(self.slots),ignore_eos=True)
        self._generation_active=True
        try: results=self.llm.generate(inputs,params,use_tqdm=False)
        finally:self._generation_active=False
        elapsed=(time.perf_counter()-begin)*1000;decisions=[]
        if len(results)!=len(inputs):raise RuntimeError('Missing batched model output')
        for result in results:
            out=result.outputs[0];distribution=out.logprobs[0]
            if any(token not in distribution for token in self.slots):raise RuntimeError('Missing legal action score')
            values=np.array([distribution[token].logprob for token in self.slots])
            probs=np.exp(values-values.max());probs/=probs.sum()
            decisions.append(PolicyDecision([self.info['actions'][int(probs.argmax())]],probs.tolist(),elapsed,self.steps,
                dict(tokens_generated=len(out.token_ids),free_form_tokens_generated=0,
                     action_slot_probabilities=[probs.tolist()],preprocessing_ms=pre_ms,
                     batch_size=len(inputs),latency_scope='whole batch service, not amortised',
                     denoising_steps_status='fixed_budget_stability_window_exceeds_budget')))
        return decisions

    def reset(self,info):
        self.info = info
        self.slots = slot_ids(self.tokenizer,len(info['actions']))
        self.llm.collective_rpc('install_action_readout',args=(self.slots,))
        self.metadata['score_transport']='selected_action_logprobs_v1'

    def set_noise_replicate(self,seed):
        self.metadata['noise_control']=self.llm.collective_rpc('set_fixed_canvas',args=(seed,))[0]

    def set_steps(self,steps):
        if self._generation_active: raise RuntimeError('Cannot change budget during generation')
        self.metadata['worker_budget']=self.llm.collective_rpc('set_step_budget',args=(steps,))[0]
        self.steps=steps
        self.metadata['runtime_denoising_budget']=steps

    def act(self,observation,state,history):
        begin = time.perf_counter()
        prompt = make_prompt(self.info,state,history,self.chunk)
        # Native Gemma image placeholder is processed by the vLLM multimodal path.
        messages = [{'role':'user','content':[{'type':'image','image':Image.fromarray(observation)},
                                              {'type':'text','text':prompt}]}]
        text = self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                                  enable_thinking=False)
        pre_ms = (time.perf_counter()-begin)*1000
        params = self.SamplingParams(max_tokens=32 if self.mode=='generate' else self.chunk,
                                   logprobs=len(self.slots),
                                   ignore_eos=self.mode!='generate')
        self._generation_active=True
        try:
            result = self.llm.generate([dict(prompt=text,multi_modal_data={'image':Image.fromarray(observation)})],
                                       params,use_tqdm=False)[0].outputs[0]
        finally: self._generation_active=False
        if self.mode=='generate':
            index = parse_action_label(result.text,len(self.slots),self.parse_mode)
            invalid=index is None
            if invalid:
                values=np.array([result.logprobs[0][token].logprob for token in self.slots])
                index=int(values.argmax())
            return PolicyDecision([self.info['actions'][index]],denoising_steps=self.steps,
                metadata=dict(text=result.text,tokens_generated=len(result.token_ids),preprocessing_ms=pre_ms,
                              invalid_output=bool(invalid),fallback='native_model_scores' if invalid else None,
                              denoising_steps_status='fixed_budget_stability_window_exceeds_budget'))
        scores,actions = [],[]
        for distribution in result.logprobs:
            if any(token not in distribution for token in self.slots):
                raise RuntimeError('vLLM did not return all action logits; refusing top-k approximation')
            values = np.array([distribution[token].logprob for token in self.slots])
            p = np.exp(values-values.max()); p /= p.sum()
            scores.append(p.tolist()); actions.append(self.info['actions'][int(p.argmax())])
        return PolicyDecision(actions,scores[0],denoising_steps=self.steps,metadata=dict(
            tokens_generated=len(result.token_ids),action_slot_probabilities=scores,preprocessing_ms=pre_ms,
            denoising_steps_status='fixed_budget_stability_window_exceeds_budget',free_form_tokens_generated=0,
            note='Sampler emits canvas token(s); decision uses legal-action distribution, not decoded text'))
