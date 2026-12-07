import unittest
from types import SimpleNamespace as NS
import numpy as np
from unittest.mock import Mock
from doom.joint_actions import JointAction,fire_guard
from doom.text_state import SituationReport,bearing


class TextJointTests(unittest.TestCase):
    def test_fresh_fire_guard_vetoes_not_aims(self):
        a=JointAction('STRAFE_LEFT',0,True)
        r=dict(ammo=20,visible=[],remembered=[dict(kind='enemy')])
        self.assertIsNotNone(fire_guard(a,r))
        r['visible']=[dict(kind='enemy',bearing_deg=0,horizontal_crosshair_overlap=True)]
        self.assertIsNone(fire_guard(a,r))
        self.assertIsNotNone(fire_guard(JointAction('FORWARD',30,True),r))
        r['ammo']=0;self.assertIsNotNone(fire_guard(a,r))
        self.assertIsNone(fire_guard(JointAction(),r))

    def test_simultaneous_controls_and_pulse(self):
        a=JointAction('STRAFE_LEFT',6,True)
        self.assertEqual(a.controls(0),[1.5,1,0,0,1,0])
        self.assertEqual(a.controls(1),[1.5,0,0,0,1,0])
        with self.assertRaises(ValueError):JointAction('FLY',0,False)
        with self.assertRaises(ValueError):JointAction('STAY',180,False)

    def test_bearing_sign(self):
        p=dict(position_x=0,position_y=0,angle=0)
        self.assertEqual(bearing(p,1,1),-45)
        self.assertEqual(bearing(p,1,-1),45)

    def test_visible_memory_expiry_no_unseen_updates(self):
        p=dict(position_x=0,position_y=0,angle=0,health=100,armor=0,selected_weapon_ammo=20,selected_weapon=2)
        label=NS(object_id=2,object_name='Zombieman',object_category='Monster',width=20,height=50,x=310,value=1,object_position_x=100,object_position_y=0)
        s=NS(screen_buffer=np.zeros((480,640,3),np.uint8),labels=[label],labels_buffer=None)
        memory=SituationReport();first=memory.build(s,p,0)
        self.assertTrue(first['visible'][0]['horizontal_crosshair_overlap'])
        s.labels=[];second=memory.build(s,p,35)
        self.assertEqual(second['visible'],[])
        self.assertEqual(second['remembered'][0]['last_seen_seconds'],1)
        self.assertNotIn('horizontal_crosshair_overlap',second['remembered'][0])
        self.assertEqual(memory.build(s,p,71)['remembered'],[])
        memory.reset();self.assertFalse(memory.memory)

    def test_corpse_not_target_or_memory(self):
        p=dict(position_x=0,position_y=0,angle=0,health=100,armor=0,selected_weapon_ammo=20,selected_weapon=2)
        s=NS(screen_buffer=np.zeros((480,640,3)),labels=[NS(object_id=1,object_name='Zombieman',object_category='Corpse')])
        self.assertEqual(SituationReport().build(s,p,0)['visible'],[])

    def test_occluded_centre_column_not_shootable(self):
        p=dict(position_x=0,position_y=0,angle=0,health=100,armor=0,selected_weapon_ammo=20,selected_weapon=2)
        mask=np.zeros((10,20),np.uint8);mask[2:8,7:9]=1
        lab=NS(object_id=1,object_name='Demon',object_category='Monster',width=6,height=6,x=7,value=1,object_position_x=100,object_position_y=0)
        s=NS(screen_buffer=np.zeros((10,20,3)),labels_buffer=mask,labels=[lab])
        self.assertFalse(SituationReport().build(s,p,0)['visible'][0]['horizontal_crosshair_overlap'])


    def test_three_text_readouts_one_batch_not_sampled_text(self):
        from policies.gemma_text_joint import GemmaTextJointPolicy
        tok=NS(encode=lambda s,**kw:[ord(s)],apply_chat_template=lambda messages,**kw:messages[0]['content'])
        llm=Mock();outputs=[]
        for selected in (3,4,1):
            probs={ord(chr(65+i)):NS(logprob=0. if i==selected else -10.) for i in range(7)}
            outputs.append(NS(outputs=[NS(logprobs=[probs],text='INVALID TEXT',token_ids=[999])],prompt_token_ids=[1,2]))
        llm.generate.return_value=outputs
        base=NS(tokenizer=tok,llm=llm,metadata={},SamplingParams=lambda **kw:kw)
        policy=GemmaTextJointPolicy(base,dict(name='test',readout='native',prompt='test'))
        result=policy.act(None,dict(visible=[],remembered=[]),[])
        self.assertEqual(result.metadata['joint'],dict(move='STRAFE_LEFT',turn_degrees=6,fire=True))
        llm.generate.assert_called_once()
        requests=llm.generate.call_args.args[0]
        self.assertEqual(len(requests),3)
        self.assertTrue(all(set(r)=={'prompt'} for r in requests))
        with self.assertRaises(ValueError):policy.act(np.zeros((2,2,3)),{},[])
