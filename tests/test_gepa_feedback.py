import json
import tempfile
from pathlib import Path
import unittest
from eval.gepa_feedback import history,diversity_rule,append_json,OutcomeCallbacks
from eval.gepa_doom import INITIAL,validate


class FeedbackTest(unittest.TestCase):
    def test_exploration_covers_new_pairs(self):
        prior=[];initial=validate(INITIAL);pairs=[]
        for n in range(1,14,2):
            rule=diversity_rule(n,prior,initial)
            c=dict(initial,ticks=rule['required_ticks'],crosshair=rule['required_crosshair'])
            pairs.append((c['ticks'],c['crosshair']));prior.append(c)
        self.assertEqual(len(set(pairs)),7)
        self.assertNotIn((initial['ticks'],initial['crosshair']),pairs)
        self.assertEqual(diversity_rule(2,prior,initial)['mode'],'refine')

    def test_outcomes_and_events_without_test_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for split,seed,kills in [('train',600,1),('validation',650,3),('test',700,99)]:
                append_json(root/'evaluation_outcomes.jsonl',dict(controller=INITIAL['controller'],split=split,seed=seed,kills=kills))
            callback=OutcomeCallbacks(root/'selection_events.jsonl')
            callback.on_candidate_rejected(dict(iteration=1,old_score=3,new_score=2,reason='not improved'))
            result=history(root)
            self.assertEqual(len(result['evaluations']),2)
            self.assertEqual(result['selection_events'][0]['event'],'rejected')
            self.assertNotIn('700',json.dumps(result))


if __name__=='__main__':unittest.main()
