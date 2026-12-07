"""Compact readout extension for the pinned vLLM DiffusionGemma worker.

The stock custom diffusion sampler does not forward logprob_token_ids to its
score helper. This replaces only that helper in the dedicated worker process.
It returns true full-vocabulary log probabilities for requested action IDs,
without altering the denoising logits, canvas, convergence, or sampled tokens.
Downstream top-k rank annotations are not meaningful and are never consumed.
"""


def install_action_readout(worker,token_ids):
    import torch
    import vllm.model_executor.models.diffusion_gemma as implementation
    from vllm.v1.outputs import LogprobsTensors

    def selected_scores(logits,num_logprobs,sampled_token_ids,**kwargs):
        slots=torch.tensor(token_ids,device=logits.device,dtype=torch.long)
        ids=torch.cat([sampled_token_ids[:,None],slots[None].expand(logits.shape[0],-1)],dim=1)
        values=logits.float().gather(1,ids)
        scores=values if kwargs.get('logits_mode',False) else values-logits.float().logsumexp(-1,keepdim=True)
        ranks=(logits>logits.gather(1,sampled_token_ids[:,None])).sum(-1)+1
        return LogprobsTensors(logprob_token_ids=ids,logprobs=scores,selected_token_ranks=ranks)

    implementation.compute_topk_scores=selected_scores
    return dict(readout='selected_action_logprobs_v1',token_ids=token_ids)


def configure_budget(states,steps,window=None):
    """Set an idle sampler's actual budget/window, including its history storage."""
    import torch
    if window is not None:
        if window<=steps:raise ValueError('Stability window must exceed the fixed budget')
        states.accepted_canvas_history=torch.zeros((states.max_num_reqs,window,states.canvas_length),
            dtype=torch.int64,device=states.device)
        states.accepted_canvas_history_len.zero_()
        states.stability_threshold=window
    if not 1<=steps<states.stability_threshold:
        raise ValueError('Budget must fit the preallocated fixed-budget stability window')
    states.max_denoising_steps=steps
    return dict(max_denoising_steps=steps,stability_threshold=states.stability_threshold,
                history_shape=list(states.accepted_canvas_history.shape))
