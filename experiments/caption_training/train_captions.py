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
        result[task] = {'n':len(data),'tp':tp,'tn':tn,'fp':fp,'fn':fn,'accuracy':(tp+tn)/len(data),'precision':ratio(tp,tp+fp),'recall':ratio(tp,tp+fn),'f1':ratio(2*tp,2*tp+fp+fn),'false_positive_rate':ratio(fp,fp+tn),'majority_class_accuracy':max(tp+fn,tn+fp)/len(data),'balanced_accuracy':((tp/(tp+fn)+tn/(tn+fp))/2 if tp+fn and tn+fp else None)}
    return {'n':len(rows),'accuracy':sum(x['predicted']==x['expected'] for x in rows)/len(rows),'by_task':result}

def evaluate(model, split, device, destination):
    import laya
    import torch
    data = read_rows('prepared/'+split+'.jsonl')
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
            
            if index % 50 == 0 or index == len(data):print(f'{index}/{len(data)}',flush=True)
    summary = metrics(results)
    summary.update(cases=len(data),truncated_cases=truncated,unknown_truncation_cases=unknown_usage,latency_median_ms=statistics.median(latency),label_status='agreement_with_weak_or_AI_draft_labels_not_verified_accuracy',model=str(model),split=split)
    save(destination.with_suffix('.json'),{'summary':summary,'decisions':results,'cases':cases})
    with destination.with_name(destination.name+'_errors.jsonl').open('w',encoding='utf-8') as f:
        for item in results:
            if item['expected']!=item['predicted']:f.write(json.dumps(item)+'\n')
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


def check():
    report=json.loads((ROOT/'prepared/summary.json').read_text())
    for name,digest in report['file_sha256'].items():
        if hashlib.sha256((ROOT/'prepared'/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Prepared file changed: '+name+'. Run prepare only for intentional data revisions.')
    for split,digest in report['source_sha256'].items():
        if hashlib.sha256((ROOT/f'raw/UCFCrime_{split.title()}.json').read_bytes()).hexdigest()!=digest:
            raise ValueError('Source changed: '+split)
    video_sets={}
    for name in ['train_uca','val_weak','test_weak_unseen_videos','val_regression','test_regression']:
        rows=read_rows('prepared/'+name+'.jsonl')
        video_sets[name]={r['source_video_id'] for r in rows}
        for r in rows:
            if not r['expected'] or set(r['expected'])!=set(r['questions']):raise ValueError('Target mismatch: '+r['id'])
            if any(type(v) is not bool for v in r['expected'].values()):raise ValueError('Non-boolean target: '+r['id'])
    from itertools import combinations
    for a,b in combinations(video_sets,2):
        if video_sets[a]&video_sets[b]:raise ValueError('Video leakage: '+a+' / '+b)
    groups={s:{r['group_id'] for r in read_rows('prepared/'+s+'_synthetic.jsonl')} for s in ['train','val','test']}
    for a,b in combinations(groups,2):
        if groups[a]&groups[b]:raise ValueError('Synthetic group leakage')
    combined=read_rows('prepared/train.jsonl')
    if len({r['id'] for r in combined})!=len(combined):raise ValueError('Duplicate training IDs')
    print('CHECK PASSED')
    print('Source captions:',report['catalog_records'])
    print('Training cases:',len(combined),'decisions:',sum(len(r['expected']) for r in combined))
    print('Labels: weak supervision and AI drafts; not human-verified ground truth.')
    return report

def config_for(args):
    return dict(epochs=args.epochs,micro_batch=1,grad_accum=16,encoder_lr=args.encoder_lr,head_lr=args.head_lr,loss='soft-ce',freeze_encoder=False,amp=False,gradient_checkpointing=True,calib_frac=0.0,calib_max=0,seed=42)

def compare(run,base,splits,device,destination):
    destination.mkdir(parents=True,exist_ok=True)
    comparison={}
    for split in splits:
        before=evaluate(base,split,device,destination/('base_'+split))
        after=evaluate(run/'checkpoint',split,device,destination/('trained_'+split))
        comparison[split]={'before':before,'after':after,'agreement_delta':after['accuracy']-before['accuracy']}
        save(destination/'comparison.json',comparison)
    return comparison

def train(args,report):
    import torch,laya
    from laya.train import TrainConfig,finetune
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable.')
    run=ROOT/'runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run.mkdir(parents=True)
    config=config_for(args)
    metadata={'base':args.base,'config':config,'data_sha256':report['file_sha256'],'device':args.device,'torch':torch.__version__,'laya':getattr(laya,'__version__','unknown'),'status':'started','label_status':report['label_status']}
    save(run/'metadata.json',metadata)
    with (run/'run.log').open('w',encoding='utf-8') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
            print('Run directory:',run,flush=True)
            command=[sys.executable,'-u','-m','laya.train_cli','--data',str(ROOT/'prepared/train.jsonl'),'--base',args.base,'--dry-run']
            checked=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            print(checked.stdout,flush=True)
            checked.check_returncode()
            match=re.search(r'(\d+) valid items, skipped: (\{[^\n]*\})',checked.stdout)
            expected=sum(len(r['expected']) for r in read_rows('prepared/train.jsonl'))
            if match is None or int(match.group(1))!=expected or match.group(2).strip()!='{}':raise RuntimeError('Loader skipped items or its output format changed. Inspect run.log.')
            print('Preflight: check every training input for inference truncation.',flush=True)
            evaluate(args.base,'train',args.device,run/'base_train_preflight')
            print('Training all encoder and head parameters in FP32:',config,flush=True)
            result=finetune(data=str(ROOT/'prepared/train.jsonl'),model_dir=args.base,output_dir=str(run/'checkpoint'),config=TrainConfig(**config),device=args.device)
            save(run/'training_summary.json',result)
            metadata['status']='checkpoint_saved'
            save(run/'metadata.json',metadata)
            gc.collect()
            if args.device.startswith('cuda'):torch.cuda.empty_cache()
            compare(run,args.base,['val_weak','val_regression','val_synthetic'],args.device,run/'validation')
            metadata['status']='validation_completed'
            save(run/'metadata.json',metadata)
    (ROOT/'latest_run.txt').write_text(run.relative_to(ROOT).as_posix(),encoding='utf-8')
    print('Checkpoint:',run/'checkpoint')
    return run

def test(run,args,report):
    metadata=json.loads((run/'metadata.json').read_text())
    if report['file_sha256']!=metadata['data_sha256']:raise RuntimeError('Data differs from training snapshot.')
    destination=run/('test_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    compare(run,metadata['base'],['test_weak_unseen_videos','test_regression','test_synthetic'],args.device,destination)
    print('Test reports:',destination)

def diagnose(run,args):
    subprocess.run([sys.executable,'-u',str(ROOT/'diagnostics/run_diagnostics.py'),'--model',str(run/'checkpoint'),'--device',args.device],check=True)

def main():
    parser=argparse.ArgumentParser(description='Complete UCA weak-supervision experiment. English artifacts; no human-verified labels implied.')
    parser.add_argument('mode',choices=['prepare','check','train','test','all','diagnose'],nargs='?',default='check')
    parser.add_argument('--base',default='convaiinnovations/laya')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--epochs',type=int,default=4)
    parser.add_argument('--encoder-lr',type=float,default=2.5e-5)
    parser.add_argument('--head-lr',type=float,default=1e-4)
    parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    if args.epochs<1:parser.error('--epochs must be positive')
    if args.mode=='prepare':
        from prepare import prepare
        print(json.dumps(prepare(),indent=2))
        return
    report=check()
    if args.mode=='check':return
    if args.mode in ['train','all']:run=train(args,report)
    else:
        pointer=ROOT/'latest_run.txt'
        if not args.run and not pointer.exists():parser.error('No completed run. Train first or provide --run RUN_DIRECTORY.')
        run=(args.run or ROOT / pointer.read_text().strip()).resolve()
    if args.mode in ['test','all']:test(run,args,report)
    if args.mode in ['diagnose','all']:diagnose(run,args)
    print('Finished:',run)

if __name__=='__main__':
    main()
