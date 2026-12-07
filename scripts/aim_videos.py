"""Side-by-side, simulation-time videos using the first predeclared seed."""
import argparse
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def comparison(root, left, right, seed, output):
    folders=[root/f'{c}-{seed}' for c in (left,right)]
    summaries=[json.loads((p/'summary.json').read_text()) for p in folders]
    paths=[sorted((p/'frames').glob('*.png')) for p in folders]
    font=ImageFont.truetype('DejaVuSans.ttf',20)
    small=ImageFont.truetype('DejaVuSans.ttf',16)
    names={'original':'Original prompt','aiming':'Aiming prompt','crosshair':'Aiming prompt + crosshair'}
    with imageio.get_writer(str(output),fps=35/8,codec='libx264',macro_block_size=1) as writer:
        for i in range(max(map(len,paths))):
            canvas=Image.new('RGB',(1280,576),'#151515');draw=ImageDraw.Draw(canvas)
            for col,(condition,frames,summary) in enumerate(zip((left,right),paths,summaries)):
                x=col*640
                with Image.open(frames[min(i,len(frames)-1)]) as frame:
                    canvas.paste(frame,(x,64))
                draw.text((x+12,6),names[condition],font=font,fill='white')
                draw.text((x+12,34),f"Seed {seed} | final kills: {int(summary['final_state']['killcount'])} | median decision: {summary['latency_ms']['50']:.0f} ms",font=small,fill='white')
                if i>=len(frames):
                    draw.rectangle((x+150,265,x+490,307),fill='black')
                    draw.text((x+170,274),'Episode ended (last frame)',font=font,fill='white')
            draw.text((12,551),'Simulation-time playback; inference pauses omitted. Same seed, 8 ticks/action, 1 denoising step.',font=small,fill='white')
            writer.append_data(np.asarray(canvas))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('results/raw/gemma-aim-v1'))
    p.add_argument('--seed',type=int,default=300);a=p.parse_args()
    comparison(a.root,'original','aiming',a.seed,Path('videos/gemma-prompt-comparison.mp4'))
    comparison(a.root,'aiming','crosshair',a.seed,Path('videos/gemma-crosshair-comparison.mp4'))
