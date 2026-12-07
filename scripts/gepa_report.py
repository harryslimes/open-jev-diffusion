"""Held-out paired results and preselected seed-500/501 comparison videos."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont


def video(a,b,output):
    episodes=[Path(x['episode']) for x in (a,b)]
    summaries=[json.loads((p/'summary.json').read_text()) for p in episodes]
    files=[sorted((p/'frames').glob('*.png')) for p in episodes]
    durations=[len(f)*s['ticks']/35 for f,s in zip(files,summaries)]
    font=ImageFont.truetype('DejaVuSans.ttf',20);small=ImageFont.truetype('DejaVuSans.ttf',16)
    # 35 fps permits exact simulation-tick alignment across different macro durations.
    with imageio.get_writer(str(output),fps=35,codec='libx264',macro_block_size=1) as writer:
        for tick in range(math.ceil(max(durations)*35)):
            canvas=Image.new('RGB',(1280,576),'#151515');draw=ImageDraw.Draw(canvas)
            for col,(f,s) in enumerate(zip(files,summaries)):
                x=col*640;i=tick//s['ticks']
                with Image.open(f[min(i,len(f)-1)]) as frame:canvas.paste(frame,(x,64))
                title='Original Gemma' if col==0 else 'GEPA / Sol selected Gemma'
                draw.text((x+12,5),title,font=font,fill='white')
                draw.text((x+12,34),f"Seed {s['seed']} | kills {int(s['final_state']['killcount'])} | {s['ticks']} ticks/action | {s['latency_ms']['50']:.0f} ms",font=small,fill='white')
                if i>=len(f):
                    draw.rectangle((x+155,265,x+490,307),fill='black')
                    draw.text((x+170,275),'Episode ended (last frame)',font=font,fill='white')
            draw.text((12,551),'Held-out seed; simulation-time playback, inference pauses omitted. Full episodes, no best-run selection.',font=small,fill='white')
            writer.append_data(np.asarray(canvas))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    data=json.loads((a.root/'heldout.json').read_text());result={}
    for name,rows in data.items():
        result[name]=dict(n=len(rows),kills=[r['kills'] for r in rows],
            mean_kills=float(np.mean([r['kills'] for r in rows])),
            std_kills=float(np.std([r['kills'] for r in rows],ddof=1)),
            survival_seconds_mean=float(np.mean([r['survival_seconds'] for r in rows])),
            ammo_used_mean=float(np.mean([r['ammo_used'] for r in rows])),
            episode_median_latency_ms_mean=float(np.mean([r['latency_ms']['50'] for r in rows])))
    assert [r['seed'] for r in data['baseline']]==[r['seed'] for r in data['winner']]
    diff=np.array(result['winner']['kills'])-np.array(result['baseline']['kills'])
    boot=np.random.default_rng(42).choice(diff,(10000,len(diff)),replace=True).mean(1)
    result['paired']=dict(mean_kills_difference=float(diff.mean()),bootstrap95=np.percentile(boot,[2.5,97.5]).tolist(),
        wins=int(sum(diff>0)),ties=int(sum(diff==0)),losses=int(sum(diff<0)))
    result['winner_config']=json.loads(json.loads((a.root/'frozen_winner.json').read_text())['controller'])
    Path('results/gepa-heldout-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for i in range(2):video(data['baseline'][i],data['winner'][i],Path(f'videos/gemma-gepa-seed-{data["baseline"][i]["seed"]}.mp4'))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
