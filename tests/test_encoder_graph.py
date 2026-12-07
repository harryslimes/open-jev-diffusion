import unittest
from types import SimpleNamespace
from policies.gemma_encoder_graph import install


class EncoderGraphTests(unittest.TestCase):
    def test_disable_restores_original_encoder(self):
        original=lambda *args,**kwargs:('original',args,kwargs)
        encoder=SimpleNamespace(forward=original)
        worker=SimpleNamespace(model_runner=SimpleNamespace(model=SimpleNamespace(vision_tower=SimpleNamespace(encoder=encoder))))
        install(worker,True)
        # Unsupported optional outputs must use original eager path, not silently
        # discard kwargs while replaying a graph that has no such outputs.
        result=encoder.forward('x','mask','positions',output_attentions=True)
        self.assertEqual(result[0],'original')
        self.assertTrue(result[2]['output_attentions'])
        self.assertEqual(worker._doom_encoder_graph_stats['fallbacks'],1)
        install(worker,False);self.assertIs(encoder.forward,original)


if __name__=='__main__':unittest.main()
