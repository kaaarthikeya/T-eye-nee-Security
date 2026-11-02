import argparse
import contextlib
import gc
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read_rows(name):
    return [json.loads(x) for x in (ROOT / name).read_text(encoding='utf-8').splitlines() if x.strip()]

def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')

def metrics(rows):
    result = {}
    for task in sorted({x['task'] for x in rows}):
        data = [x for x in rows if x['task'] == task]
        tp = sum(x['predicted'] and x['expected'] for x in data)
        tn = sum(not x['predicted'] and not x['expected'] for x in data)
        fp = sum(x['predicted'] and not x['expected'] for x in data)
        fn = sum(not x['predicted'] and x['expected'] for x in data)
        ratio = lambda a,b: a/b if b else None
        result[task] = {'n':len(data),'tp':tp,'tn':tn,'fp':fp,'fn':fn,'accuracy':(tp+tn)/len(data),'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn),'false_positive_rate':ratio(fp,fp+tn),'majority_class_accuracy':max(tp+fn,tn+fp)/len(data)}
    return {'n':len(rows),'accuracy':sum(x['predicted']==x['expected'] for x in rows)/len(rows),'by_task':result}

def evaluate(model, split, device, destination):
    import laya
    import torch
    data = read_rows(split+'.jsonl')
    agent = laya.Agent(str(model), device=device)
    sync = lambda: torch.cuda.synchronize() if device.startswith('cuda') else None
    results, latency, cases = [], [], []
    truncated = 0
    unknown_usage = 0
    print('Evaluating:', model, 'split:', split, flush=True)
    with torch.inference_mode():
        for row in data[:3]:
            agent.predict(row['state'], row['questions'])
        sync()
        for index,row in enumerate(data,1):
            sync()
            start = time.perf_counter()
            prediction = agent.predict(row['state'],row['questions'])
            sync()
            elapsed = (time.perf_counter()-start)*1000
            latency.append(elapsed)
            usage = prediction.get('usage',{})
            truncated += bool(usage.get('truncated',False))
            unknown_usage += 'truncated' not in usage
            cases.append({'id':row['id'],'result':prediction,'latency_ms':elapsed})
            for task,expected in row['expected'].items():
                probability = float(prediction['answers'][task]['noul'])
                if not math.isfinite(probability) or not 0 <= probability <= 1:
                    raise ValueError('Invalid probability: '+str(probability))
                results.append({'id':row['id'],'task':task,'expected':expected,'predicted':probability>=0.5,'probability':probability})
            print(f'{index}/{len(data)}',flush=True)
    summary = metrics(results)
    summary.update(cases=len(data),truncated_cases=truncated,unknown_truncation_cases=unknown_usage,latency_median_ms=statistics.median(latency),label_status='agreement_with_ai_draft_policy_conditioned_labels',model=str(model),split=split)
    save(destination.with_suffix('.json'),{'summary':summary,'decisions':results,'cases':cases})
    print(json.dumps(summary,indent=2),flush=True)
    del agent
    gc.collect()
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    if truncated or unknown_usage:
        raise RuntimeError('Input truncation was detected or could not be verified. Results were saved; inspect before continuing.')
    return summary

class Tee:
    def __init__(self, terminal, file):
        self.terminal,self.file=terminal,file
    def write(self, text):
        self.terminal.write(text)
        self.file.write(text)
        self.file.flush()
        return len(text)
    def flush(self):
        self.terminal.flush()
        self.file.flush()

