from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class PolicyDecision:
    actions: list[str]
    scores: list[float] | None = None
    latency_ms: float = 0.0
    denoising_steps: int = 0
    metadata: dict = field(default_factory=dict)


class DoomPolicy(Protocol):
    def reset(self, episode_info: dict): ...
    def act(self, observation, state: dict, history: list) -> PolicyDecision: ...


def make_prompt(info, state, history, chunk=1):
    import json
    options = '\n'.join(f'{chr(65+i)}: {a.replace("_", " ").lower()}'
                        for i, a in enumerate(info['actions']))
    duration=(f'Action durations in game ticks: {info["action_durations"]}. {info.get("action_description", "")}\n'
              if 'action_durations' in info else f'Choose the next action, lasting {info["ticks"]} game ticks.\n')
    return (f'You control Doom from the current screenshot. {info["task"]}\n'
            + duration + f'{options}\n'
            + (f'Game state: {json.dumps(state, sort_keys=True)}\n' if state else '')
            + f'Recent actions: {history[-4:]}\n'
            + ('Return only the uppercase option letter.' if chunk == 1 else
               f'Plan the next {chunk} actions. Return exactly {chunk} adjacent uppercase option letters, '
               'one for each consecutive action. Repeated actions are allowed.'))


def slot_ids(tokenizer, count):
    ids = [tokenizer.encode(chr(65+i), add_special_tokens=False) for i in range(count)]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != count:
        raise ValueError('Action letters must be distinct single tokens')
    return [x[0] for x in ids]


def parse_action_label(text, count, mode='strict'):
    """Accept only an unambiguous legal letter, optionally on its own first line."""
    import re
    match=(re.fullmatch(r'\s*([A-N])\s*',text) if mode=='strict' else
           re.match(r'\s*([A-N])[ \t]*(?:\r?\n|$)',text))
    if match and ord(match[1])-65<count:return ord(match[1])-65
    return None
