"""Opt-in exact-shape capture of the HF vision encoder, not its mask builder.

Uses the pinned Gemma4VisionEncoder operation order unchanged. Mask construction
stays eager because it contains host-side checks. One cached shape only; unknown
shapes fall back to the original encoder. No backend or precision change.
"""
import types


def install(worker,enabled):
    import torch
    from transformers.masking_utils import create_bidirectional_mask
    from transformers.modeling_outputs import BaseModelOutputWithPast
    encoder=worker.model_runner.model.vision_tower.encoder
    if not hasattr(encoder,'_doom_graph_original'):encoder._doom_graph_original=encoder.forward
    original=encoder._doom_graph_original
    stats=dict(enabled=enabled,captures=0,replays=0,fallbacks=0,error=None,initial_exact=None)
    worker._doom_encoder_graph_stats=stats
    if not enabled:
        encoder.forward=original;return stats
    cache={}

    def forward(this,inputs_embeds,attention_mask,pixel_position_ids=None,**kwargs):
        if kwargs or pixel_position_ids is None or stats['error']:
            stats['fallbacks']+=1
            return original(inputs_embeds,attention_mask,pixel_position_ids,**kwargs)
        mask=create_bidirectional_mask(config=this.config,inputs_embeds=inputs_embeds,attention_mask=attention_mask)
        key=(tuple(inputs_embeds.shape),inputs_embeds.dtype,tuple(pixel_position_ids.shape),
             None if mask is None else (tuple(mask.shape),mask.dtype))
        if cache and key not in cache:
            stats['fallbacks']+=1;return original(inputs_embeds,attention_mask,pixel_position_ids)
        if not cache:
            try:
                reference=original(inputs_embeds,attention_mask,pixel_position_ids).last_hidden_state
                x=inputs_embeds.clone();pos=pixel_position_ids.clone();m=None if mask is None else mask.clone()
                def body():
                    h=x;emb=this.rotary_emb(h,pos)
                    for layer in this.layers[:this.config.num_hidden_layers]:
                        h=layer(h,attention_mask=m,position_embeddings=emb,position_ids=pos)
                    return h
                stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):out=body()
                torch.cuda.current_stream().wait_stream(stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):out=body()
                graph.replay()
                stats['initial_exact']=torch.equal(reference,out)
                stats['initial_max_abs_diff']=float((reference-out).abs().max())
                if not stats['initial_exact']:raise RuntimeError('Encoder graph changed hidden states on capture input')
                cache[key]=(graph,x,pos,m,out);stats['captures']+=1
            except Exception as exc:
                stats['error']=f'{type(exc).__name__}: {exc}';stats['fallbacks']+=1
                return original(inputs_embeds,attention_mask,pixel_position_ids)
        graph,x,pos,m,out=cache[key]
        x.copy_(inputs_embeds);pos.copy_(pixel_position_ids)
        if m is not None:m.copy_(mask)
        graph.replay();stats['replays']+=1
        return BaseModelOutputWithPast(last_hidden_state=out)

    encoder.forward=types.MethodType(forward,encoder)
    return stats
