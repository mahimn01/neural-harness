"""Verify the post's numerical claims using archived records; no inference or network."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from summarize import mcnemar_exact

def rows(path):
    return [json.loads(line) for line in path.open()]

def main():
    output={}
    records={}
    for tag in ['edited_32k','base_nothink','base_budget6k','edited_budget6k']:
        records[tag]=r=rows(ROOT/'runs'/f'{tag}.jsonl')
        output[tag]={'n':len(r),'correct':sum(x['correct'] for x in r),'cap':json.loads((ROOT/'runs'/f'{tag}.meta.json').read_text())['max_tokens']}
    a={r['unique_id']:r['correct'] for r in records['edited_budget6k']}
    b={r['unique_id']:r['correct'] for r in records['base_budget6k']}
    only_a=sum(a[k] and not b[k] for k in a);only_b=sum(b[k] and not a[k] for k in a)
    output['matched_budget_pair']={'only_edited':only_a,'only_base':only_b,'p_mcnemar':mcnemar_exact(only_a,only_b)}
    for arm in ['base','astra']:
        r=rows(ROOT/'runs/sd1/gen'/f'test__{arm}__s0.jsonl')
        output['fresh_'+arm]={'n':len(r),'correct':sum(x['correct'] for x in r),'loops':sum(x['loop'] for x in r),'cap_hits':sum(x['hit_cap'] for x in r)}
    ids=set(json.loads((ROOT/'runs/subset_ids.json').read_text())['unique_ids'])
    ref=json.loads((ROOT/'models/edited/eval/scores_edited_math500.json').read_text())['per_problem']
    grades=[x for r in ref if r['id'] in ids for x in r['correct']]
    output['independent_reference_same_subset']={'samples':len(grades),'accuracy':sum(grades)/len(grades)}
    output['adapter_bytes']=(ROOT/'adapters/astra_loop_fix/adapter_model.safetensors').stat().st_size
    output['diagnosis_summary']=json.loads((ROOT/'runs/sd1/report.json').read_text())['summary']
    print(json.dumps(output,indent=2))
if __name__=='__main__':main()
