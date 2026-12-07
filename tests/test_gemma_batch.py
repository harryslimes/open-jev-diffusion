"""Verify batched request/response association without GPU dependencies."""
import unittest
from types import SimpleNamespace
import numpy as np
from policies.diffusiongemma import DiffusionGemmaPolicy


class BatchTest(unittest.TestCase):
    def test_isolated_inputs_and_ordered_outputs(self):
        policy=DiffusionGemmaPolicy.__new__(DiffusionGemmaPolicy)
        policy.mode='direct';policy.chunk=1;policy.steps=1;policy.slots=[10,11,12]
        policy.info={'task':'test','actions':['TURN_LEFT','TURN_RIGHT','SHOOT'],'ticks':8}
        policy.tokenizer=SimpleNamespace(apply_chat_template=lambda messages,**kw:messages[0]['content'][1]['text'])
        policy.SamplingParams=lambda **kw:kw
        received=[]
        def generate(inputs,params,**kwargs):
            received.extend(inputs)
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[10+i],logprobs=[{
                token:SimpleNamespace(logprob=0. if j==i else -5.) for j,token in enumerate(policy.slots)}])]) for i in range(2)]
        policy.llm=SimpleNamespace(generate=generate)
        frames=[np.zeros((16,16,3),dtype=np.uint8),np.full((16,16,3),255,dtype=np.uint8)]
        decisions=policy.act_batch(frames,[{},{}],[['TURN_LEFT'],['SHOOT']])
        self.assertEqual([d.actions for d in decisions],[['TURN_LEFT'],['TURN_RIGHT']])
        self.assertIn("['TURN_LEFT']",received[0]['prompt']);self.assertIn("['SHOOT']",received[1]['prompt'])
        self.assertEqual(np.asarray(received[0]['multi_modal_data']['image']).max(),0)
        self.assertEqual(np.asarray(received[1]['multi_modal_data']['image']).min(),255)
        self.assertFalse(policy._generation_active)
        self.assertTrue(all(d.metadata['batch_size']==2 for d in decisions))


if __name__=='__main__':unittest.main()
