import unittest
from unittest.mock import patch
from types import SimpleNamespace
from policies.base import PolicyDecision
from policies.gemma_presence import PresenceGatedPolicy
from eval.frame_lab import options_for,prompt_for,metrics


class PresenceTests(unittest.TestCase):
    def test_binary_schema_and_presence_metrics(self):
        options,labels=options_for('presence','identity')
        self.assertEqual(options,['absent','present'])
        self.assertIn('Bullet holes',prompt_for('presence',options,labels))
        rows=[dict(chosen='near_left',label='present',latency_ms=1,legal_mass=1,generated_choice='near_left')]
        self.assertEqual(metrics(rows,'precision')['accuracy'],1)

    def test_gate_skips_aim_for_empty_frame(self):
        for present in (False,True):
            calls=[]
            class FakeReadout:
                def __init__(self,base,kind,zoom=False):self.kind=kind;self.ids=[1,2] if kind=='presence' else [1,2,3,4,5,6];self.metadata={}
                def reset(self,info):pass
                def act(self,*args):
                    calls.append(self.kind)
                    label=('present' if present else 'absent') if self.kind=='presence' else 'fire'
                    return PolicyDecision(['SHOOT'],metadata=dict(classification=label,option_probabilities={label:1.}))
            base=SimpleNamespace(llm=SimpleNamespace(collective_rpc=lambda *a,**kw:None))
            with patch('policies.gemma_presence.GemmaAlignmentPolicy',FakeReadout):
                policy=PresenceGatedPolicy(base);policy.reset({'actions':['WAIT','SHOOT']})
                decision=policy.act(None,{},[])
            self.assertEqual(calls,['presence','precision'] if present else ['presence'])
            self.assertEqual(decision.metadata['classification'],'fire' if present else 'absent')
            self.assertEqual(decision.metadata['model_calls'],2 if present else 1)


if __name__=='__main__':unittest.main()
