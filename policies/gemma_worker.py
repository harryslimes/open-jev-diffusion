"""Project-local workaround for the pinned vLLM nightly's MM LoRA regression."""
from vllm.v1.worker.gpu_worker import Worker


class DoomGPUWorker(Worker):
    def set_encoder_graph(self,enabled):
        from .gemma_encoder_graph import install
        return install(self,enabled)

    def encoder_graph_diagnostics(self):
        return getattr(self,'_doom_encoder_graph_stats',{})

    def set_vision_attention(self,backend):
        """Restrict only the HF vision tower's SDPA backend; preserve its mask."""
        import types
        from torch.nn.attention import sdpa_kernel,SDPBackend
        # vLLM calls patch_embedder / encoder / pooler separately; it bypasses
        # vision_tower.forward. Scope the backend around the executed encoder.
        tower=self.model_runner.model.vision_tower.encoder
        if not hasattr(tower,'_doom_original_forward'):
            tower._doom_original_forward=tower.forward
        original=tower._doom_original_forward
        self._doom_vision_calls=0
        if backend=='default':tower.forward=original
        elif backend=='cudnn':
            def forward(this,*args,**kwargs):
                self._doom_vision_calls+=1
                with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):return original(*args,**kwargs)
            tower.forward=types.MethodType(forward,tower)
        else:raise ValueError(backend)
        return dict(vision_attention=backend,vision_hook='encoder.forward.v2',mask='unchanged',resolution='unchanged')

    def vision_attention_diagnostics(self):
        return dict(encoder_hook_calls=getattr(self,'_doom_vision_calls',0))

    def seed_runtime_rng(self,seed):
        """Serial diagnostic reproducibility; only call while generation is idle."""
        import torch
        torch.manual_seed(int(seed))
        return int(seed)

    def enable_noise_trace(self):
        """Diagnostic-only input trace; CPU synchronisations exclude timing use."""
        import types
        model_state=self.model_runner.model_state
        original=model_state.prepare_inputs
        self._doom_noise_trace=[]
        def traced(this,batch,requests):
            result=original(batch,requests)
            state=this.diffusion_states
            slots=batch.idx_mapping[:batch.num_reqs]
            self._doom_noise_trace.append(dict(
                input_ids=batch.input_ids[:batch.num_tokens].cpu().tolist(),
                draft_count=int(batch.num_draft_tokens),
                canvas=state.canvas[slots].cpu().tolist(),
                steps=state.step[slots].cpu().tolist(),
                encoder=state.is_encoder_phase[slots].cpu().tolist(),
                embed_sum=float(result['inputs_embeds'].float().sum()),
                sc_sum=float(state.self_conditioning_embeds[slots].float().sum())))
            return result
        model_state.prepare_inputs=types.MethodType(traced,model_state)

    def enable_layer_trace(self):
        """Diagnostic only: narrow differing outputs to a backbone component."""
        import torch
        def hook(name):
            def capture(module,args,output):
                tensor=output[0] if isinstance(output,tuple) else output
                if isinstance(tensor,torch.Tensor) and self._doom_noise_trace:
                    row=self._doom_noise_trace[-1]
                    row.setdefault('layers',{})[name]=dict(sum=float(tensor.float().sum()),
                        first=tensor.flatten()[:8].float().cpu().tolist())
            return capture
        for name,module in self.model_runner.model.named_modules():
            if name.startswith('model.layers.') and (len(name.split('.'))==3 or name.startswith('model.layers.0.')):
                module.register_forward_hook(hook(name))
        model=self.model_runner.model
        original=model.compute_logits
        def logits(hidden):
            output=original(hidden)
            if self._doom_noise_trace:
                self._doom_noise_trace[-1]['raw_action_logits']=output[:,self._doom_action_token_ids].float().cpu().tolist()
            return output
        model.compute_logits=logits

    def drain_noise_trace(self):
        result=self._doom_noise_trace
        self._doom_noise_trace=[]
        return result

    def clear_idle_kv_cache(self):
        """Diagnostic only: isolate reads of unwritten cache between requests."""
        import torch
        count=0;seen=set()
        for module in self.model_runner.model.modules():
            cache=getattr(module,'kv_cache',None)
            for tensor in cache if isinstance(cache,(list,tuple)) else [cache]:
                if isinstance(tensor,torch.Tensor) and tensor.numel() and tensor.data_ptr() not in seen:
                    seen.add(tensor.data_ptr());tensor.zero_();count+=1
        return count

    def set_fixed_canvas(self,seed):
        """Controlled one-step noise replicate, invariant to request order/batching.

        All requests in this replicate start at the same seeded random canvas.
        This is an explicitly labelled noise-control ablation, not stock sampling.
        """
        import torch,types
        state=self.model_runner.model_state.diffusion_states
        if state.max_denoising_steps!=1:raise ValueError('Fixed canvas currently verified only for one-step scoring')
        generator=torch.Generator(device='cpu');generator.manual_seed(int(seed))
        canvas=torch.randint(0,state.vocab_size,(state.canvas_length,),generator=generator).to(state.device)
        state._doom_fixed_canvas=canvas
        state._doom_init_count=0
        def fixed_init(this,slots):
            this.canvas[slots]=this._doom_fixed_canvas
            this._doom_init_count+=1
        state.init_canvas=types.MethodType(fixed_init,state)
        return dict(seed=int(seed),tokens=canvas.cpu().tolist(),mode='fixed_seeded_canvas_one_step_v1')

    def noise_diagnostics(self):
        state=self.model_runner.model_state.diffusion_states
        sampler=self.model_runner.sampler
        return dict(init_count=getattr(state,'_doom_init_count',None),
            fixed_tokens=getattr(state,'_doom_fixed_canvas',state.canvas[:0]).cpu().tolist(),
            sampler_shares_state=getattr(sampler,'diffusion_states',None) is state,
            max_steps=state.max_denoising_steps)

    def set_step_budget(self, steps, window=None):
        state=self.model_runner.model_state
        # Called only after the owning synchronous LLM.generate has returned.
        # Worker request maps may still retain finished IDs until the next
        # scheduler update, so map non-emptiness is not an activity test.
        from .gemma_readout import configure_budget
        return configure_budget(state.diffusion_states,steps,window)

    def install_action_readout(self, token_ids):
        self._doom_action_token_ids=token_ids
        from .gemma_readout import install_action_readout
        return install_action_readout(self, token_ids)

    def load_model(self, *, load_dummy_weights=False):
        import os
        if os.environ.get('DOOM_DETERMINISTIC_MOE')=='1':
            from .gemma_determinism import install_cutlass_finalize
            install_cutlass_finalize()
        super().load_model(load_dummy_weights=load_dummy_weights)
        from vllm.model_executor.models.diffusion_gemma import DiffusionGemmaForConditionalGeneration
        model=self.model_runner.model
        if isinstance(model,DiffusionGemmaForConditionalGeneration) and not hasattr(model,'_enable_mm_lora'):
            # DiffusionGemma borrows Gemma4's image method, but this nightly's
            # constructor omits the new flag. This experiment uses no MM LoRA.
            model._enable_mm_lora=False
