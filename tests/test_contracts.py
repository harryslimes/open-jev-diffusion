import json
from pathlib import Path
import unittest


class Contracts(unittest.TestCase):
    def test_scenario_actions_have_real_controls(self):
        root=Path(__file__).resolve().parents[1]
        schema=json.loads((root/'configs/actions.json').read_text())
        scenarios=json.loads((root/'configs/scenarios.json').read_text())
        for scenario in scenarios.values():
            self.assertEqual(len(set(scenario['actions'])),len(scenario['actions']))
            for action in scenario['actions']:
                self.assertEqual(len(schema['actions'][action]),len(schema['buttons']))
        self.assertEqual(schema['actions']['SHOOT'][schema['buttons'].index('ATTACK')],1)
        self.assertEqual(schema['actions']['TURN_LEFT'][schema['buttons'].index('TURN_RIGHT')],0)

    def test_multitoken_option_labels_rejected(self):
        from policies.base import slot_ids
        class Tokenizer:
            def encode(self,*args,**kwargs):return [1,2]
        with self.assertRaises(ValueError):slot_ids(Tokenizer(),3)

    def test_prompt_does_not_invent_state(self):
        from policies.base import make_prompt
        text=make_prompt(dict(actions=['SHOOT','TURN_LEFT'],task='Survive',ticks=4),{},[])
        self.assertNotIn('Game state:',text)
        self.assertIn('A: shoot',text)

    def test_answer_parser_does_not_mine_letters_from_prose(self):
        from policies.base import parse_action_label
        self.assertEqual(parse_action_label('C\n\nI will shoot.',3,'leading'),2)
        self.assertIsNone(parse_action_label('C\n\nI will shoot.',3,'strict'))
        self.assertIsNone(parse_action_label('Consider shooting.',3,'leading'))
        self.assertIsNone(parse_action_label('<|action_128|>',3,'leading'))
        self.assertIsNone(parse_action_label('D',3,'leading'))


if __name__=='__main__':unittest.main()
