"""Render paired fresh-seed clips; final counts are labels, not live counters."""
import json
from pathlib import Path
import subprocess


def main():
    root=Path('results/raw/presence-lab-v1/03-live-validation')
    for seed in (3500,3501):
        folders=[root/f'{seed}-{kind}' for kind in ('zoom-baseline','presence-gated')]
        records=[json.loads((p/'summary.json').read_text()) for p in folders]
        labels=[f"{kind} final - {r['kills']} kills, {r['misses']} misses" for kind,r in zip(('Zoom only','Presence gate'),records)]
        filters=[]
        for i,label in enumerate(labels):
            filters.append(f'[{i}:v]tpad=stop_mode=clone:stop_duration=40,pad=640:520:0:40:black,'
                f"drawtext=text='{label}':fontcolor=white:fontsize=20:x=8:y=10[v{i}]")
        filters.append('[v0][v1]hstack=inputs=2[out]')
        subprocess.run(['ffmpeg','-n','-loglevel','error','-i',str(folders[0]/'gameplay.mp4'),
            '-i',str(folders[1]/'gameplay.mp4'),'-filter_complex',';'.join(filters),'-map','[out]',
            '-t',str(max(r['game_seconds'] for r in records)+1),'-c:v','libx264','-pix_fmt','yuv420p',
            '-movflags','+faststart',f'videos/presence-gated-{seed}-paired.mp4'],check=True)


if __name__=='__main__':main()
