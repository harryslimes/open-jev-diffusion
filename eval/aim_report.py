"""Summarize frame confusion/thresholds and live trials without retuning."""
import json
from pathlib import Path
from PIL import Image,ImageDraw
from .ring_report import report


def main():
    root=Path('results/raw/aim-lab-v1');frames={}
    for name in ('01-frame-development','04-heldout-frames'):
        path=root/name/'predictions.jsonl'
        if not path.exists():continue
        rows=[json.loads(s) for s in path.read_text().splitlines()];frames[name]={}
        for config in sorted({r['config'] for r in rows}):
            group=[r for r in rows if r['config']==config];positive=[r for r in group if r['label']=='fire'];negative=[r for r in group if r['label']!='fire']
            metrics=dict(n=len(group),fire_opportunities=len(positive),nonfire_opportunities=len(negative),
                true_fire=sum(r['chosen']=='fire' for r in positive),false_fire=sum(r['chosen']=='fire' for r in negative))
            if name=='01-frame-development':
                metrics['threshold_screen']={str(t):dict(
                    true_fire=sum(r['chosen']=='fire' and r['scores']['fire']>=t for r in positive),
                    false_fire=sum(r['chosen']=='fire' and r['scores']['fire']>=t for r in negative))
                    for t in (.9,.99,.999,.9999,.99999)}
            frames[name][config]=metrics
    live={p.name:report([p]) for p in root.iterdir() if p.is_dir() and (p/'episodes.json').exists()}
    result=dict(frames=frames,live=live,selection='configs/models/aiming_v2.json')
    Path('results/aiming-summary.json').write_text(json.dumps(result,indent=2))
    # Contact sheet of every old miss, grouped without selection/cherry-picking.
    audit=json.loads(Path('results/aim-miss-audit.json').read_text())
    misses=[r for r in audit['shots'] if not r['hit']]
    sheet=Image.new('RGB',(5*256,((len(misses)+4)//5)*216),'#202020');draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(misses):
        x=(i%5)*256;y=(i//5)*216
        sheet.paste(Image.open(r['frame']).resize((256,192)),(x,y))
        draw.text((x+3,y+195),f"{r['episode'][:4]} #{r['step']} err={r['decision_start_error']:.1f}",fill='white')
    sheet.save('results/aim-misses-contact-sheet.jpg')
    print(json.dumps(frames,indent=2))


if __name__=='__main__':main()
