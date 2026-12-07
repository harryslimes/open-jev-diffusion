"""Paired diagnostic clips; explicitly selected to show improvement and failure."""
import subprocess
from pathlib import Path


def main():
    root=Path('results/raw/alignment-live-v1')
    for scenario,misses in [('basic',(18,2)),('defend_the_center',(2,6))]:
        inputs=[root/f'{scenario}-2201-{kind}'/'gameplay.mp4' for kind in ('control','perception')]
        labels=[f'Direct control: 1 kill, {misses[0]} misses',f'Alignment: 1 kill, {misses[1]} misses']
        filters=[]
        for i,label in enumerate(labels):
            # Freeze the shorter completed episode; captions are final totals.
            filters.append(f'[{i}:v]tpad=stop_mode=clone:stop_duration=8,pad=640:520:0:40:black,'
                f"drawtext=text='{label}':fontcolor=white:fontsize=20:x=10:y=10[v{i}]")
        filters.append('[v0][v1]hstack=inputs=2[out]')
        dest=Path('videos')/f'alignment-live-{scenario}-paired.mp4'
        subprocess.run(['ffmpeg','-n','-loglevel','error','-i',str(inputs[0]),'-i',str(inputs[1]),
            '-filter_complex',';'.join(filters),'-map','[out]','-t','8','-c:v','libx264',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True)


if __name__=='__main__':main()
