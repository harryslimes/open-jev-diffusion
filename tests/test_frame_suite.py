import unittest


class FrameSuiteTest(unittest.TestCase):
    def test_label_geometry_and_shot_truth(self):
        from eval.frame_corpus import classify
        self.assertEqual(classify(None,640,False),'absent')
        self.assertEqual(classify(dict(x=200,width=30),640,False),'left')
        self.assertEqual(classify(dict(x=400,width=30),640,False),'right')
        self.assertEqual(classify(dict(x=300,width=40),640,True),'fire')
        self.assertEqual(classify(dict(x=300,width=40),640,False),'ambiguous')

    def test_mapping_permutations_preserve_semantics(self):
        from eval.frame_lab import options_for
        from doom.combat import ACTIONS
        for variant in ('identity','rotate','reverse','relabel'):
            options,labels=options_for('control',variant)
            self.assertEqual(set(options),set(ACTIONS));self.assertEqual(len(set(labels)),6)
        self.assertEqual(options_for('control','relabel')[1],list('UVWXYZ'))


if __name__=='__main__':unittest.main()
