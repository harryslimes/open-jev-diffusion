import unittest
from types import SimpleNamespace
from unittest.mock import patch
from policies.base import PolicyDecision
from policies.gemma_conditional import ConditionalPresencePolicy


class ConditionalTests(unittest.TestCase):
    def make_policy(self,presence,aim):
        calls=[];queues={'presence':iter(presence),'precision':iter(aim)}
        class Readout:
            def __init__(self,base,kind,zoom=False):self.kind=kind;self.ids=[1];self.metadata={}
            def reset(self,info):pass
            def act(self,observation,state,history):
                assert state=={} and history==[]
                label=next(queues[self.kind]);calls.append((self.kind,label))
                return PolicyDecision(['SHOOT' if label=='fire' else 'WAIT'],metadata=dict(classification=label,option_probabilities={label:1.}))
        base=SimpleNamespace(llm=SimpleNamespace(collective_rpc=lambda *a,**k:None))
        with patch('policies.gemma_presence.GemmaAlignmentPolicy',Readout):policy=ConditionalPresencePolicy(base)
        policy.reset({'actions':['WAIT','SHOOT']})
        return policy,calls

    def test_reuses_only_three_turns_then_rechecks(self):
        policy,calls=self.make_policy(['present','present'],['left']*5)
        out=[policy.act(None,{'privileged':123},['SHOOT']) for _ in range(5)]
        self.assertEqual([r.metadata['model_calls'] for r in out],[2,1,1,1,2])
        self.assertEqual(sum(k=='presence' for k,v in calls),2)

    def test_vetoes_shot_if_target_disappeared(self):
        policy,calls=self.make_policy(['present','absent','absent'],['left','fire'])
        policy.act(None,{},[]);shot=policy.act(None,{},[])
        self.assertEqual(shot.metadata['classification'],'absent')
        self.assertTrue(shot.metadata['shot_veto'])
        self.assertEqual(shot.actions,['WAIT'])
        self.assertEqual(policy.remaining,0)
        policy.act(None,{},[])
        self.assertEqual(calls[-1],('presence','absent'))

    def test_shot_resets_confirmation_and_next_frame_is_checked(self):
        policy,calls=self.make_policy(['present','present','absent'],['near_left','fire'])
        policy.act(None,{},[]);shot=policy.act(None,{},[])
        self.assertEqual(shot.metadata['classification'],'fire')
        self.assertTrue(shot.metadata['pre_shot_check'])
        self.assertEqual(policy.remaining,0)
        policy.act(None,{},[]);self.assertEqual(calls[-1],('presence','absent'))

    def test_reset_clears_confirmation(self):
        policy,_=self.make_policy(['present'],['right'])
        policy.act(None,{},[]);self.assertEqual(policy.remaining,3)
        policy.reset({'actions':['WAIT','SHOOT']});self.assertEqual(policy.remaining,0)


if __name__=='__main__':unittest.main()
