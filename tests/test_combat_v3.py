import unittest
from doom.combat import objective,SPEC,ACTIONS


class ObjectiveTest(unittest.TestCase):
    def test_misses_and_damage_cost(self):
        m=dict(kills=2,damage_dealt=20,hit_rounds=2,missed_rounds=0,rounds_fired=2,damage_taken=0)
        good=objective(m)[0]
        self.assertGreater(good,objective(dict(m,missed_rounds=10,rounds_fired=12))[0])
        self.assertGreater(good,objective(dict(m,damage_taken=100))[0])
        self.assertEqual(good,objective(dict(m,damage_dealt=2000))[0])
        idle=dict(kills=0,damage_dealt=0,hit_rounds=0,missed_rounds=0,rounds_fired=0,damage_taken=0)
        self.assertLess(objective(idle)[0],0)
        self.assertGreater(good,objective(idle)[0])

    def test_controls(self):
        self.assertIn('WAIT',ACTIONS)
        self.assertTrue(all(f'TURN_{s}_{n}' in ACTIONS for s in ('LEFT','RIGHT') for n in ('SMALL','LARGE')))

    def test_noise_replicates_are_not_independent_worlds(self):
        from eval.combat_report import paired,FIELDS
        a=[dict(scenario='basic',seed=1,**{k:0 for k in FIELDS}) for _ in range(2)]
        b=[dict(scenario='basic',seed=1,**{k:1 for k in FIELDS}) for _ in range(2)]
        result=paired(a,b)
        self.assertEqual(result['score']['n_worlds'],1)
        self.assertEqual(result['score']['mean_difference'],1)


if __name__=='__main__':unittest.main()
