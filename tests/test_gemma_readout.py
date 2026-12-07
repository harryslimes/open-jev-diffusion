"""Numerical contract independent of vLLM/GPU imports."""
import sys
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch


class ReadoutContract(unittest.TestCase):
    def test_deterministic_finalize_disables_atomic_reduction(self):
        from policies.gemma_determinism import deterministic_finalize
        wrapped=deterministic_finalize(lambda *args,**kwargs:(args,kwargs))
        args,kwargs=wrapped('input',use_fused_finalize=True,do_finalize=True)
        self.assertEqual(args,('input',))
        self.assertFalse(kwargs['use_fused_finalize'])
        self.assertTrue(kwargs['do_finalize'])

    def test_budget_reallocates_history_and_reports_effective_values(self):
        import torch
        from policies.gemma_readout import configure_budget
        state=SimpleNamespace(max_num_reqs=1,canvas_length=4,device='cpu',stability_threshold=2,
            accepted_canvas_history=torch.zeros(1,2,4,dtype=torch.int64),
            accepted_canvas_history_len=torch.ones(1,dtype=torch.int32))
        result=configure_budget(state,48,50)
        self.assertEqual(result['history_shape'],[1,50,4])
        self.assertEqual(state.accepted_canvas_history_len.item(),0)
        self.assertEqual(configure_budget(state,4)['max_denoising_steps'],4)
        with self.assertRaises(ValueError):configure_budget(state,50)

    def test_selected_scores_equal_full_vocabulary_normalization(self):
        try: import torch
        except ImportError: self.skipTest('torch unavailable')
        names=['vllm','vllm.model_executor','vllm.model_executor.models',
               'vllm.model_executor.models.diffusion_gemma','vllm.v1','vllm.v1.outputs']
        modules={name:ModuleType(name) for name in names}
        modules['vllm.v1.outputs'].LogprobsTensors=lambda **kwargs:SimpleNamespace(**kwargs)
        with patch.dict(sys.modules,modules):
            from policies.gemma_readout import install_action_readout
            install_action_readout(None,[1,3,5])
            logits=torch.tensor([[0.,1.,2.,3.,4.,5.],[6.,5.,4.,3.,2.,1.]])
            sampled=logits.argmax(-1)
            result=modules[names[3]].compute_topk_scores(logits,3,sampled)
            expected=logits.log_softmax(-1).gather(1,result.logprob_token_ids)
            torch.testing.assert_close(result.logprobs,expected)
            self.assertEqual(result.logprob_token_ids[:,1:].tolist(),[[1,3,5],[1,3,5]])


if __name__=='__main__':unittest.main()
