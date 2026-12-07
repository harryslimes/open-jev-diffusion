"""Render evidence table from raw-derived aggregate results, without selecting best episodes."""
import json
from pathlib import Path

rows=json.loads(Path('results/aggregate.json').read_text())
lines=['# Measured experiment table','',
       'Generated from `results/aggregate.json`; raw episode paths are included there. '
       'Intervals are episode bootstrap intervals; three episodes give weak uncertainty estimates. '
       'Different observation/vision/control conditions are separate rows, not a ranked leaderboard.','',
       '| Policy / run | Scenario | Input | Mode | Ticks / chunk / execute / steps | Vision | n | Reward mean ± SD | Kills | Median / p95 ms | CUDA GiB | Device GiB |',
       '|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|']
for r in rows:
    sd='n/a' if r['reward_std'] is None else f'{r["reward_std"]:.3f}'
    mode=r['mode']+(f' ({r["parser"]})' if r['mode']=='generate' else '')
    device=f'{r.get("peak_device_used_bytes",0)/2**30:.2f}' if r['device_memory_attributable_to_policy'] else 'CPU control'
    lines.append(f'| {r["policy"]} / {Path(r["experiment"]).name} | {r["scenario"]} | {r["observation"]} | {mode} | '
                 f'{r["ticks"]} / {r["chunk"]} / {r["execute"]} / {r["steps"]} | {r["vision"]} | {r["n"]} | '
                 f'{r["reward_mean"]:.3f} ± {sd} | {r["kills_mean"]:.2f} | '
                 f'{r["latency_ms"]["50"]:.1f} / {r["latency_ms"]["95"]:.1f} | '
                 f'{r["peak_cuda_bytes"]/2**30:.2f} | {device} |')
lines+=['','Device 0 means not sampled in early runs, not zero GPU use. CUDA is caller-process allocation; '
        'for vLLM it excludes the model worker. Device-wide memory includes display/driver overhead. '
        'All gameplay uses synchronous simulation; videos use simulation time.']
Path('results/measured_table.md').write_text('\n'.join(lines)+'\n')

confirmation=['# Reserved-seed combat confirmation','',
    'Seeds 200–202 were excluded from fitting and configuration selection. '
    'Three episodes remain a small sample; these are not held-out maps.','',
    '| Policy | Mode | Mean kills ± SD | Median / p95 ms | Raw experiment |',
    '|---|---|---:|---:|---|']
for r in rows:
    if r['scenario']!='defend_the_center' or sorted(r['seeds'])!=[200,201,202]:continue
    confirmation.append(f'| {r["policy"]} | {r["mode"]} | {r["kills_mean"]:.2f} ± {r["kills_std"]:.2f} | '
        f'{r["latency_ms"]["50"]:.1f} / {r["latency_ms"]["95"]:.1f} | {r["experiment"]} |')
Path('results/confirmation_table.md').write_text('\n'.join(confirmation)+'\n')
