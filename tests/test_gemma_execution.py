import os
import sys
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
import unittest


class ExecutionSettingsTest(unittest.TestCase):
    def test_speed_options_are_explicit_and_defaults_preserved(self):
        from policies.diffusiongemma import DiffusionGemmaPolicy
        calls=[]
        def make_llm(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(collective_rpc=lambda *a,**k:[{}],get_tokenizer=lambda:None)
        vllm=ModuleType('vllm');vllm.LLM=make_llm;vllm.SamplingParams=dict
        with patch.dict(sys.modules,{'vllm':vllm}),patch.dict(os.environ,{}):
            original=DiffusionGemmaPolicy()
            self.assertTrue(calls[-1]['enforce_eager'])
            self.assertNotIn('compilation_config',calls[-1])
            config={'mode':0,'cudagraph_mode':'FULL'}
            faster=DiffusionGemmaPolicy(enforce_eager=False,compilation_config=config)
            self.assertFalse(calls[-1]['enforce_eager'])
            self.assertEqual(calls[-1]['compilation_config'],config)
            self.assertEqual(faster.metadata['compilation_config'],config)
            self.assertTrue(original.metadata['enforce_eager'])


if __name__=='__main__':unittest.main()
