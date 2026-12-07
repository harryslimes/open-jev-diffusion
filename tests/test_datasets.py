import json
from pathlib import Path
import tempfile
import unittest
from training.datasets import split_episodes,transitions


class DatasetContracts(unittest.TestCase):
    def test_splits_and_action_windows_never_cross_episodes(self):
        with tempfile.TemporaryDirectory() as root:
            for seed in (0,6):
                folder=Path(root)/f'episode-{seed}';folder.mkdir()
                (folder/'summary.json').write_text(json.dumps(dict(seed=seed,complete=True)))
                rows=[dict(frame=f'{i}.png',action=a) for i,a in enumerate(('TURN_LEFT','SHOOT'))]
                (folder/'steps.jsonl').write_text('\n'.join(map(json.dumps,rows)))
            train,val=split_episodes(root,{6})
            self.assertEqual([x.name for x in train],['episode-0'])
            self.assertEqual([x.name for x in val],['episode-6'])
            rows=list(transitions(train[0],horizon=4))
            self.assertEqual(rows[0]['future_actions'],['TURN_LEFT','SHOOT'])
            self.assertEqual(rows[1]['future_actions'],['SHOOT'])
            self.assertIsNone(rows[1]['next_image'])


if __name__=='__main__':unittest.main()
