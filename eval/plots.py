"""Export a standalone measured latency / combat-quality figure."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    rows=json.loads(Path('results/aggregate.json').read_text())
    rows=[r for r in rows if r['scenario']=='defend_the_center' and r['policy'] not in ('oracle','cycle')]
    fig,ax=plt.subplots(figsize=(10,6))
    for i,r in enumerate(rows):
        label=f"{r['policy']} {r['mode']} t{r['ticks']} c{r['chunk']}/e{r['execute']} s{r['steps']} {r['observation']} {r['vision']}"
        if r.get('prompt_tokenizer')=='reused_pinned_instance':label+=' tokenizer-reused'
        if r['mode']=='generate':label+=f" {r['parser']}"
        ax.errorbar(r['latency_ms']['50'],r['kills_mean'],yerr=r.get('kills_std'),fmt='o',capsize=2,label=label)
    ax.set(xlabel='Median decision latency (ms)',ylabel='Mean kills (3 episodes unless labeled otherwise)',
           title='Live Doom combat — episode SD bars; conditions differ')
    ax.set_xscale('log');ax.grid(alpha=.2)
    ax.legend(fontsize=6,loc='upper left',bbox_to_anchor=(1,1))
    fig.savefig('results/combat_latency.png',dpi=160,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
