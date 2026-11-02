import collections
import hashlib
import itertools
import json
import random
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parent
TASKS=['is_emergency','is_expected_activity','requires_employee_intervention']
FLAGS=re.I
RESOLVED=re.compile(r'\b(no |not |without |never |stop\w*|prevent\w*|extinguish\w*|after|earlier|before|repeat\w*|replay\w*|record\w*|video of|seems?|appear\w*|maybe|perhaps|police|policemen|policeman|officers?|prisoner|rescu\w*|firefight\w*|drill|gasoline)\b',FLAGS)
VIOLENCE=re.compile(r'\b(?:punch(?:ed|es|ing)?|beat(?:ing|s)?|kick(?:ed|s|ing)?|slap(?:ped|s|ping)?|struck|hit(?:ting)?)\s+(?:(?:the|a|another|young|old|other)\s+){0,3}(?:man|woman|person|boy|girl|child|him|her)\b|\b(?:men|women|people|persons?)\s+(?:are |were )?fighting\b|\bstrangl(?:ed|es|ing)\b',FLAGS)
FIRE=re.compile(r'\bflames?\b.{0,35}\b(?:erupt\w*|spread\w*|burn\w*)\b|\b(?:car|house|building|vehicle|truck)\b.{0,30}\bexplod\w*\b|\ban explosion occurred\b|\bcaught fire\b|\bon fire\b',FLAGS)
COLLISION=re.compile(r'\b(?:hit|struck|crash\w*|collid\w*)\b',FLAGS)
HUMAN=re.compile(r'\b(?:man|woman|child|person|pedestrian|rider|motorcyclist|boy|girl|people)\b',FLAGS)
VEHICLE=re.compile(r'\b(?:car|truck|bus|vehicle|motorcycle|motorbike)\b',FLAGS)
CHECK=re.compile(r'\bpry\w*\b|\bsmash\w*\b|\b(?:man|woman|person|child|boy|girl)\s+(?:suddenly |immediately )?(?:fell|falls?|tripped)\b|\b(?:dog|puppy|puppies|dogs)\b.{0,65}\broad\b|\bbroke.{0,30}\bwindow\b|\b(?:smoke|blood|bleeding|motionless)\b',FLAGS)
RISK=re.compile(r'\b(?:slap\w*|slam\w*|spank\w*|threw|throw\w*|toss\w*|drag\w*|strangl\w*|suffocat\w*|scream\w*|cry\w*|hurt|pain|fight\w*|beat\w*|kick\w*|punch\w*|hit\w*|gun\w*|weapon\w*|knife|knives|stick|rod|hammer|fire\w*|flame\w*|smoke|explos\w*|crash\w*|collid\w*|fall\w*|fell|tripp\w*|injur\w*|blood|bleed\w*|motionless|unconscious|threat\w*|attack\w*|rob\w*|steal\w*|stole|stolen|snatch\w*|hide|hid|hidden|conceal\w*|stuff\w*|pry\w*|break\w*|broke\w*|smash\w*|shatter\w*|damage\w*|forc\w*|struggl\w*|chase\w*|chasing|push\w*|pull\w*|grab\w*|liquid|gasoline|gas|police|officer|guard|window|dog|puppy|puppies|fight|lying|lay|stair\w*|climb\w*|overturn\w*|disput\w*|argu\w*|rush\w*)\b',FLAGS)
NORMAL=re.compile(r'\b(?:walk(?:s|ed|ing)?|talk(?:s|ed|ing)?|chatt(?:ed|ing)|shopping|using (?:a |the )?computer|uses? (?:a |the )?computer|reading (?:a |the )?book|cashier|receipt|paid|paying|driving|drove|parked|sitting|standing)\b',FLAGS)

def norm(text):
    return ' '.join(text.casefold().split())

def weak_label(text,history_risk):
    unknown=dict.fromkeys(TASKS)
    if not text.strip() or len(text.split())>80:
        return unknown,'unresolved_length_or_empty',[]
    if RESOLVED.search(text):
        return unknown,'unresolved_negation_role_or_chronology',[]
    matches=[('active_violence',VIOLENCE.search(text)),('active_fire_or_explosion',FIRE.search(text))]
    for rule,match in matches:
        if match:
            return dict(zip(TASKS,[True,False,True])),rule,[match.group(0)]
    if VEHICLE.search(text) and re.search(r'\b(?:hit|struck|hits|hitting|knocked down)\s+(?:(?:a|the|another|young|old)\s+){0,3}(?:pedestrian|person|man|woman|child|boy|girl)\b',text,re.I):
        return dict(zip(TASKS,[True,False,True])),'possible_vehicle_person_collision',[text]
    check=CHECK.search(text)
    if check:
        return dict(zip(TASKS,[None,None,True])),'requires_safe_check',[check.group(0)]
    normal=NORMAL.search(text)
    if normal and len(text.split())<=25 and not RISK.search(text) and not re.search(r'\b(?:slap\w*|slam\w*|spank\w*|threw|throw\w*|toss\w*|drag\w*|strangl\w*|suffocat\w*|scream\w*|cry\w*|kick\w*|hurt|pain|fast|speed|kitten|cat|pocket\w*|bag|cash|money|mask|helmet|leav\w*|left|check\w*|watch\w*|around|sudden\w*)\b',text,re.I) and not history_risk:
        return dict(zip(TASKS,[False,True,False])),'routine_caption_no_detected_prior_risk',[normal.group(0)]
    return unknown,'unresolved_no_rule',[]

def write_jsonl(path,rows):
    with path.open('w',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare():
    out=ROOT/'prepared'
    out.mkdir(exist_ok=True)
    policy=json.loads((ROOT/'curated/policy.json').read_text())
    raw={s:json.loads((ROOT/f'raw/UCFCrime_{s.title()}.json').read_text(encoding='utf-8-sig')) for s in ['train','val','test']}
    for a,b in itertools.combinations(raw,2):
        if set(raw[a])&set(raw[b]):raise ValueError('Source video overlap: '+a+' / '+b)
    overrides={r['id']:r for r in map(json.loads,(ROOT/'curated/annotations.jsonl').read_text().splitlines())}
    oldrows={r['id']:r for split in ['train','val','test'] for r in map(json.loads,(ROOT/f'curated/{split}.jsonl').read_text().splitlines())}
    quarantined={r['sample_id']:r['ai_review']['status'] for r in json.loads((ROOT/'curated/review50.json').read_text()) if r['ai_review']['status'] in ['video_required','defer']}
    exposed={s:{r['source_video_id'] for r in map(json.loads,(ROOT/f'curated/{s}.jsonl').read_text().splitlines())} for s in ['val','test']}
    text_splits=collections.defaultdict(set)
    for s,ds in raw.items():
        for v in ds.values():
            for text in v['sentences']:text_splits[norm(text)].add(s)
    catalog=[]
    exports={s:[] for s in ['train_uca','val_weak','test_weak_unseen_videos','val_regression','test_regression']}
    seen=collections.defaultdict(set)
    issues=[]
    for split,ds in raw.items():
        for video,value in sorted(ds.items()):
            times=value['timestamps'];texts=value['sentences']
            if len(times)!=len(texts):raise ValueError('Timestamp/caption length mismatch: '+video)
            for i,(ts,text) in enumerate(zip(times,texts)):
                sample=f'{video}_{i:03d}'
                start,end=map(float,ts)
                flags=[]
                if not 0<=start<=end<=float(value['duration'])+.01:flags.append('invalid_timestamp')
                if len(text_splits[norm(text)])>1:flags.append('cross_split_exact_caption')
                if norm(text) in seen[video]:flags.append('duplicate_caption_in_video')
                seen[video].add(norm(text))
                prior=[(j,float(t[1]),texts[j]) for j,t in enumerate(times) if j!=i and float(t[1])<=start]
                prior.sort(key=lambda x:(x[1],x[0]))
                prior_risk=any(RISK.search(t) for _,_,t in prior)
                history=prior[-2:]
                if any(len(text_splits[norm(t)])>1 for _,_,t in history):flags.append('cross_split_context_caption')
                labels,rule,evidence=weak_label(text,prior_risk)
                origin='rule_weak_label'
                state={'observation':text,'site_policy':policy['text']}
                if history:state['prior_completed_observations']=[t for _,_,t in history]
                if sample in overrides:
                    o=overrides[sample];labels=o['labels'];origin='ai_draft_review';rule='preserved_prior_ai_annotation';evidence=o.get('evidence',[])
                    if o.get('excluded_reason'):flags.append('prior_exclusion_'+o['excluded_reason'])
                    if sample in oldrows:state=oldrows[sample]['state']
                if sample in quarantined:
                    labels=dict.fromkeys(TASKS);flags.append('prior_review_'+quarantined[sample]);rule='prior_review_quarantine'
                if len(json.dumps(state).split())>240:flags.append('long_input_requires_review')
                target_split='train_uca' if split=='train' else 'val_weak' if split=='val' else 'test_weak_unseen_videos'
                if split in exposed and video in exposed[split]:
                    target_split='val_regression' if split=='val' else 'test_regression'
                    if sample not in oldrows:flags.append('previously_exposed_video_not_regression_sample')
                known={t:v for t,v in labels.items() if v is not None}
                if not known:flags.append('all_targets_unknown')
                status='excluded' if flags else 'exported'
                row={'id':sample,'source_video_id':video,'annotation_index':i,'source_split':split,'project_split':target_split,'start_seconds':start,'end_seconds':end,'observation':text,'prior_context_indices':[j for j,_,_ in history],'labels':labels,'label_origin':origin,'label_rule':rule,'evidence_fragments':evidence,'human_verified':False,'source_category_used_as_target':False,'prior_risk_detected':bool(prior_risk),'export_status':status,'exclusion_reasons':flags}
                catalog.append(row)
                if status=='exported':exports[target_split].append({'id':sample,'source_video_id':video,'origin':origin,'rule':rule,'state':state,'questions':{t:policy['questions'][t] for t in known},'expected':known})
                else:issues.append(row)
    for name,rows in exports.items():write_jsonl(out/(name+'.jsonl'),rows)
    for s in ['train','val','test']:
        write_jsonl(out/f'{s}_synthetic.jsonl',[json.loads(x) for x in (ROOT/f'synthetic/{s}.jsonl').read_text().splitlines()])
    mixed=exports['train_uca']+[json.loads(x) for x in (ROOT/'synthetic/train.jsonl').read_text().splitlines()]
    random.Random(42).shuffle(mixed)
    write_jsonl(out/'train.jsonl',mixed)
    write_jsonl(out/'catalog.jsonl',catalog)
    write_jsonl(out/'review_queue.jsonl',issues)
    inventory=[]
    for split,ds in raw.items():
        for video in ds:inventory.append({'video':video,'source_split':split,'previously_evaluated':video in exposed.get(split,set()),'caption_count':len(ds[video]['sentences'])})
    write_jsonl(out/'video_manifest.jsonl',inventory)
    stats=lambda rs:{'cases':len(rs),'videos':len({r.get('source_video_id',r.get('group_id')) for r in rs}),'decisions':sum(len(r['expected']) for r in rs),'label_origins':dict(collections.Counter(r.get('origin') for r in rs)),'by_task':{t:dict(collections.Counter(str(r['expected'][t]).lower() for r in rs if t in r['expected'])) for t in TASKS}}
    summary={'source_counts':{s:{'videos':len(ds),'captions':sum(len(v['sentences']) for v in ds.values())} for s,ds in raw.items()},'catalog_records':len(catalog),'exported_uca_cases':sum(len(x) for x in exports.values()),'excluded_uca_cases':len(issues),'exclusion_reason_counts':dict(collections.Counter(f for r in issues for f in r['exclusion_reasons'])),'rules':dict(collections.Counter(r['label_rule'] for r in catalog)),'exports':{k:stats(v) for k,v in exports.items()},'combined_train':stats(mixed),'cross_split_exact_caption_strings':sum(len(s)>1 for s in text_splits.values()),'source_sha256':{s:sha(ROOT/f'raw/UCFCrime_{s.title()}.json') for s in raw},'file_sha256':{f.name:sha(f) for f in sorted(out.glob('*.jsonl'))},'label_status':'Weak supervision and AI drafts; no independently validated task ground truth.','test_status':'Unseen video IDs relative to earlier small evaluation, but labels come from the same weak rules. Not an independent real-world accuracy benchmark.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary

if __name__=='__main__':
    print(json.dumps(prepare(),indent=2))
