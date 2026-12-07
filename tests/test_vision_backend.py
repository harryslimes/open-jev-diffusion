import importlib.util
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch


class VisionBackendTest(unittest.TestCase):
    def test_hooks_actual_encoder_and_restores_it(self):
        worker_module=ModuleType('vllm.v1.worker.gpu_worker');worker_module.Worker=object
        spec=importlib.util.spec_from_file_location('_test_doom_worker',Path(__file__).parents[1]/'policies/gemma_worker.py')
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{'vllm.v1.worker.gpu_worker':worker_module}):spec.loader.exec_module(module)
        worker=module.DoomGPUWorker()
        original=lambda value:value+1
        outer=lambda:None
        encoder=SimpleNamespace(forward=original)
        tower=SimpleNamespace(encoder=encoder,forward=outer)
        worker.model_runner=SimpleNamespace(model=SimpleNamespace(vision_tower=tower))
        result=worker.set_vision_attention('cudnn')
        self.assertEqual(result['vision_hook'],'encoder.forward.v2')
        self.assertEqual(encoder.forward(3),4)
        self.assertEqual(worker.vision_attention_diagnostics()['encoder_hook_calls'],1)
        self.assertIs(tower.forward,outer)
        worker.set_vision_attention('default')
        self.assertIs(encoder.forward,original)
        with self.assertRaises(ValueError):worker.set_vision_attention('invalid')


if __name__=='__main__':unittest.main()
