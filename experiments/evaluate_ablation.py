"""Replay original verification decisions and ablations, without ML dependencies.
Usage: python evaluate_ablation.py --source model_manager.py --results far_frr_results_....zip
The source must be trusted and match the SHA-256 in protocol.json.
"""
import argparse
import ast
import contextlib
import csv
import hashlib
import io
import json
import statistics
import time
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

METHODS = ('top1', 'top3', 'hybrid', 'no_aliases', 'no_reverse',
           'no_ctc_fallback', 'no_ctc_all', 'no_top3', 'no_aliases_no_ctc_fallback')

def read_source(path):
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.split('/')[-1] == 'model_manager.py']
            assert len(names) == 1, 'Expected one model_manager.py in source archive'
            return z.read(names[0])
    return path.read_bytes()

class Reader:
    def __init__(self, path):
        self.path = path
        self.z = zipfile.ZipFile(path) if path.is_file() else None
    def read(self, name):
        if self.z:
            files = [n for n in self.z.namelist() if n.split('/')[-1] == name]
            assert len(files) == 1, name
            return self.z.read(files[0]).decode('utf-8-sig')
        return (self.path / name).read_text(encoding='utf-8-sig')
    def rows(self, name):
        return list(csv.DictReader(io.StringIO(self.read(name))))

# Extract the exact original evaluate method and only its pure helper functions.
# AST edits remove one specified rule, rather than independently reimplementing it.
def compile_variant(source, variant):
    tree = ast.parse(source.decode('utf-8-sig'))
    original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModularSpeechEngine')
    method = next(n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate')
    nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ('clean_text','to_cyrillic')) or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('LAT_TO_CYR','COARTICULATION_ALIASES') for t in n.targets))]
    removed = []
    class Edit(ast.NodeTransformer):
        def visit_If(self, node):
            test = ast.unparse(node.test)
            if variant == 'no_reverse' and test == 'reversed_target and (top1_lbl == reversed_target or ctc_heard == reversed_target)':
                removed.append('reverse'); return None
            if variant in ('no_ctc_fallback','no_aliases_no_ctc_fallback') and test == 'ctc_heard and (ctc_heard == target_cyr or (len(target_cyr) == 2 and target_cyr in ctc_heard))':
                removed.append('ctc_fallback'); return None
            return self.generic_visit(node)
        def visit_For(self,node):
            if variant == 'no_top3' and ast.unparse(node.iter) == 'enumerate(ranked[:3])':
                removed.append('top3'); return None
            return self.generic_visit(node)
    method = Edit().visit(method)
    if variant in ('no_reverse','no_ctc_fallback','no_top3','no_aliases_no_ctc_fallback'):
        assert len(removed) == 1, (variant, removed)
    mod = ast.fix_missing_locations(ast.Module(body=nodes+[method], type_ignores=[]))
    env = {'time': time, 'preprocess_mic_audio': lambda *a,**k: None, 'print':lambda *a,**k:None}
    exec(compile(mod,'<audited model_manager.py>','exec'),env)
    if variant in ('no_aliases','no_aliases_no_ctc_fallback'):
        env['COARTICULATION_ALIASES'] = {}
    return env['evaluate']

def metrics(rows, method):
    tp=fn=fp=tn=rev_n=rev_fp=alias_n=alias_fp=0
    for r in rows:
        pos=int(r['positive']); yes=int(r[method]); rev=int(r['reverse_case']); alias=int(r['alias_case'])
        tp+=pos*yes; fn+=pos*(1-yes); fp+=(1-pos)*yes; tn+=(1-pos)*(1-yes)
        rev_n+=rev; rev_fp+=rev*yes; alias_n+=alias; alias_fp+=alias*yes
    return dict(TP=tp,FN=fn,FP=fp,TN=tn,FAR_pct=100*fp/(fp+tn),FRR_pct=100*fn/(tp+fn),
                balanced_error_pct=50*(fp/(fp+tn)+fn/(tp+fn)),reverse_n=rev_n,reverse_FP=rev_fp,
                alias_n=alias_n,alias_FP=alias_fp,alias_FAR_pct=100*alias_fp/alias_n if alias_n else '',
                reverse_FAR_pct=100*rev_fp/rev_n if rev_n else '')

def save_csv(path, rows):
    assert rows
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,default=Path('model_manager.py')); p.add_argument('--results',type=Path,required=True); p.add_argument('--out',type=Path); a=p.parse_args()
    reader=Reader(a.results); protocol=json.loads(reader.read('protocol.json')); assert protocol['status']=='complete'
    source=read_source(a.source); digest=hashlib.sha256(source).hexdigest(); assert digest==protocol['source_sha256'], 'Source SHA-256 mismatch; use original version from previous experiment.'
    variants={m:compile_variant(source,m) for m in METHODS[2:]}
    out=a.out or Path('ablation_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    summary=[]; fold_rows=[]; target_rows=[]; transitions=[]
    for cat,tier,n,k in [('singles','letters',130,10),('pairs','syllables',689,53)]:
        recordings=reader.rows(cat+'_recordings.csv'); trials=reader.rows(cat+'_trials.csv'); rec={r['record_id']:r for r in recordings}; known={r['target'] for r in trials}
        assert len(rec)==len(recordings)==n and len(known)==k and len(trials)==n*k
        assert len({(r['record_id'],r['target']) for r in trials})==n*k
        cfg={tier:{'min_conf':protocol['runtime_thresholds'][tier]}}
        groups=defaultdict(list); targets=defaultdict(list)
        for r in trials:
            x=rec[r['record_id']]; truth=x['true_label']; target=r['target']; assert truth==r['true_label'] and x['fold']==r['fold'] and x['speaker']==r['speaker']
            assert int(r['positive'])==int(truth==target)
            rank=[(x[f'top{i}'],float(x[f'top{i}_score'])) for i in (1,2,3)]
            assert int(r['top1'])==int(target==rank[0][0]) and int(r['top3'])==int(target in {l for l,_ in rank})
            for m,fn in variants.items():
                heard='' if m=='no_ctc_all' else x['ctc']
                obj=SimpleNamespace(cfg=cfg,tiers={'syllables':{'known_cyr':known}}, feature_extractor=lambda *a,**k:None,_predict_ranked=lambda *a,**k:rank,_decode_ctc_raw=lambda *a,**k:heard)
                accepted=int(bool(fn(obj,'unused.wav',target,None)[0]))
                if m=='hybrid': assert accepted==int(r['hybrid']), ('Baseline mismatch',cat,r['record_id'],target)
                r[m]=accepted
            groups[int(r['fold'])].append(r); targets[target].append(r)
        assert sum(int(r['positive']) for r in trials)==n and len(groups)==5
        for m in METHODS:
            row=dict(category=cat,method=m,**metrics(trials,m)); folds=[metrics(v,m) for v in groups.values()]
            for key in ('FAR_pct','FRR_pct','balanced_error_pct'):
                row[key+'_fold_mean']=statistics.mean(f[key] for f in folds); row[key+'_fold_sd']=statistics.stdev(f[key] for f in folds)
            summary.append(row)
            for fold,v in sorted(groups.items()): fold_rows.append(dict(category=cat,method=m,fold=fold,**metrics(v,m)))
            for target,v in sorted(targets.items()): target_rows.append(dict(category=cat,method=m,target=target,**metrics(v,m)))
            if m not in ('top1','top3','hybrid'):
                pos_lost=pos_gained=neg_fixed=neg_new=0
                for r in trials:
                    base=int(r['hybrid']); now=int(r[m]); pos=int(r['positive'])
                    pos_lost+=pos*base*(1-now); pos_gained+=pos*(1-base)*now
                    neg_fixed+=(1-pos)*base*(1-now); neg_new+=(1-pos)*(1-base)*now
                transitions.append(dict(category=cat,method=m,positive_accept_lost=pos_lost,positive_accept_gained=pos_gained,false_accept_fixed=neg_fixed,false_accept_new=neg_new))
        save_csv(out/(cat+'_ablation_trials.csv'),trials)
        print(cat, 'baseline matches all',len(trials),'trials')
    save_csv(out/'summary.csv',summary); save_csv(out/'folds.csv',fold_rows); save_csv(out/'targets.csv',target_rows); save_csv(out/'transitions.csv',transitions)
    (out/'protocol.json').write_text(json.dumps(dict(source_sha256=digest,source_protocol=protocol,baseline_match=True,methods=list(METHODS),
        no_ctc_fallback='Remove CTC acceptance only; CTC can still veto reversal.',no_ctc_all='Supply empty CTC transcript; removes both acceptance and CTC reversal veto.',
        no_aliases='Empty alias mapping only.',no_reverse='Remove reversal veto only.',no_top3='Remove thresholded Top-3 loop only; retain Top-1 and CTC.',
        no_aliases_no_ctc_fallback='Combine two removals; exploratory, not independent model selection.',
        balanced_error='(FAR+FRR)/2; equal weight for the two error types, not a pedagogical cost estimate.',
        limitations='Replay same out-of-fold Top-3 and CTC predictions; no retraining, no new test data; original experiment limitations apply.'),ensure_ascii=False,indent=2),encoding='utf-8')
    for r in summary: print(f"{r['category']:7} {r['method']:28} FAR={r['FAR_pct']:7.3f}% FRR={r['FRR_pct']:7.3f}% BER={r['balanced_error_pct']:7.3f}%")
    print('Results:',out)
if __name__=='__main__': main()
