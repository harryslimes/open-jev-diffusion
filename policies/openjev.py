"""Pinned AlexWortega NLI scoring; exact upstream text renderer for reproduction."""
import sys
from pathlib import Path
import numpy as np
import torch
from .base import PolicyDecision

REVISION = '8c9db06441316f3fff7a68feb7da3fea79a5eff7'


class OpenJEVPolicy:
    def __init__(self, **kwargs):
        from huggingface_hub import snapshot_download
        root = Path(__file__).resolve().parents[1] / 'external/AlexWortega/openjev'
        sys.path.insert(0, str(root))
        from modeling_openjev import OpenJevCrossEncoder
        path = snapshot_download('AlexWortega/openjev', revision=REVISION,
                                 allow_patterns=['qwen3.5-4b-nli/*'])
        self.ce = OpenJevCrossEncoder(path, subfolder='qwen3.5-4b-nli', bs=16)
        # Import only render_text without executing the upstream training driver.
        import ast
        tree = ast.parse((root / 'code/doom.py').read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'render_text')
        namespace = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), 'upstream_render_text', 'exec'), namespace)
        self.render = namespace['render_text']
        self.metadata = dict(model='AlexWortega/openjev', revision=REVISION, precision='bfloat16',
                             readout='P(entailment) per option', observation='privileged_labels_text')

    def reset(self, info):
        if info['scenario'] != 'defend_the_center':
            raise ValueError('Exact Alex text renderer applies only to defend_the_center')
        self.info = info

    def act(self, observation, state, history):
        if 'enemies' not in state:
            raise ValueError('Alex reproduction requires explicit privileged_labels mode')
        s = dict(state, ammo=int(state['selected_weapon_ammo']), health=int(state['health']))
        premise = self.render(s)
        descriptions = {'TURN_LEFT': 'turn left', 'TURN_RIGHT': 'turn right', 'SHOOT': 'attack'}
        scores = self.ce.predict([(premise, f'The correct action is: {descriptions[a]}')
                                  for a in self.info['actions']])[:, 1]
        return PolicyDecision([self.info['actions'][int(scores.argmax())]], scores.tolist(),
                              metadata=dict(tokens_generated=0, scores_are='independent_entailment'))


class OraclePolicy:
    """Privileged labels teacher, restricted to the combat scenario."""
    metadata = dict(model='scripted_oracle', observation='privileged_labels_text')

    def __init__(self, **kwargs): pass

    def reset(self, info):
        if info['scenario'] != 'defend_the_center':
            raise ValueError('Combat oracle is not a navigation teacher')

    def act(self, observation, state, history):
        enemies = state['enemies']
        action = 'TURN_LEFT'
        if enemies:
            off = enemies[0]['off']
            action = 'SHOOT' if abs(off) < .03 and state['selected_weapon_ammo'] > 0 else (
                'TURN_LEFT' if off < 0 else 'TURN_RIGHT')
        return PolicyDecision([action])
