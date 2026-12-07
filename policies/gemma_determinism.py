"""Opt-in deterministic expert reduction for the pinned FlashInfer CUTLASS API."""
from functools import wraps


def deterministic_finalize(call):
    @wraps(call)
    def invoke(*args,**kwargs):
        kwargs['use_fused_finalize']=False
        return call(*args,**kwargs)
    return invoke


def install_cutlass_finalize():
    import inspect
    from flashinfer.fused_moe import cutlass_fused_moe
    import vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe as backend
    if 'use_fused_finalize' not in inspect.signature(cutlass_fused_moe).parameters:
        raise RuntimeError('Installed FlashInfer lacks deterministic CUTLASS finalize')
    backend.flashinfer_cutlass_fused_moe=deterministic_finalize(backend.flashinfer_cutlass_fused_moe)
