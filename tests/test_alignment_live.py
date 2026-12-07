import unittest
from types import SimpleNamespace
import numpy as np
from policies.gemma_alignment import GemmaAlignmentPolicy
from doom.combat import ACTIONS


class AlignmentLiveTest(unittest.TestCase):
    def test_perception_mapping_uses_model_scores(self):
        for winner,action in enumerate(['WAIT','TURN_LEFT_SMALL','SHOOT','TURN_RIGHT_SMALL']):
            out=SimpleNamespace(logprobs=[{i:SimpleNamespace(logprob=0. if i==winner else -20.) for i in range(4)}],
                                text='ABCD'[winner],token_ids=[winner])
            base=SimpleNamespace(metadata={},tokenizer=SimpleNamespace(
                encode=lambda x,**kw:[ord(x)-65],apply_chat_template=lambda *args,**kw:'prompt'),
                llm=SimpleNamespace(collective_rpc=lambda *args,**kw:None,
                    generate=lambda *args,**kw:[SimpleNamespace(outputs=[out])]),
                SamplingParams=lambda **kw:kw)
            policy=GemmaAlignmentPolicy(base,'perception');policy.reset({'actions':ACTIONS})
            decision=policy.act(np.zeros((480,640,3),dtype=np.uint8),{},[])
            self.assertEqual(decision.actions,[action])
            self.assertAlmostEqual(sum(decision.scores),1.)
            self.assertFalse(decision.metadata['invalid_generated_answer'])


if __name__=='__main__':unittest.main()
