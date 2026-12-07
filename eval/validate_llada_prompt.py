"""Verify tokenizer reuse preserves upstream rendered prompts and token IDs."""
import copy
import json
from pathlib import Path
import sys
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from policies.llada_v import MODEL,REVISION
from policies.base import make_prompt
from doom.env import SCENARIOS

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'external/LLaDA-V/train'))
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token

tokenizer=AutoTokenizer.from_pretrained(snapshot_download(MODEL,revision=REVISION))
records=[]
for scenario in SCENARIOS:
    info=dict(SCENARIOS[scenario],scenario=scenario,ticks=4)
    original=copy.deepcopy(conv_templates['llava_llada'])
    original.append_message(original.roles[0],'<image>\n'+make_prompt(info,{},[],1))
    original.append_message(original.roles[1],None)
    # This invokes the old upstream lazy load once for comparison, not inference.
    text_before=original.get_prompt()
    upstream_tokenizer=original.tokenizer
    original.tokenizer=tokenizer
    text_after=original.get_prompt()
    assert text_before==text_after
    ids_before=tokenizer_image_token(text_before,upstream_tokenizer,-200)
    ids_after=tokenizer_image_token(text_after,tokenizer,-200)
    assert ids_before==ids_after
    records.append(dict(scenario=scenario,text_equal=True,token_ids_equal=True,tokens=len(ids_before)))
Path('results/llada_prompt_parity.json').write_text(json.dumps(dict(model=MODEL,revision=REVISION,checks=records),indent=2)+'\n')
print(records)
