"""Read-only offline CPU benchmark of the actual ModularSpeechEngine.evaluate().
Run from the project folder: python benchmark_full_pipeline.py
Requires existing local project models, original WAVs and cached Hugging Face model.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='4'
os.environ['KERAS_BACKEND']='torch'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse
import contextlib
import csv
import hashlib
import io
import json
import random
import statistics
import subprocess
import sys
import threading
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset_utils import parse_filename
BASE='anton-l/wav2vec2-large-xlsr-53-ukrainian'

def select_samples(n=30):
    rng=random.Random(42); groups={'singles':[],'pairs':[]}
    for p in sorted((ROOT/'dataset_augmented').glob('*_orig.wav')):
        speaker,label,augmentation,cat=parse_filename(p)
        if augmentation=='orig':
            groups[cat].append((p,label))
    for cat,expected in [('singles',130),('pairs',689)]:
        if len(groups[cat])!=expected: raise ValueError(f'{cat}: expected {expected} original WAVs, found {len(groups[cat])}')
        # Sample without replacement; identical list for each format, 2 separate warmups.
        groups[cat]=rng.sample(groups[cat],n+2)
    return groups

def save_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

class RSSMonitor:
    def __init__(self,process):
        self.process=process; self.stop=threading.Event(); self.peak=process.memory_info().rss
    def __enter__(self):
        def sample():
            while not self.stop.wait(.02): self.peak=max(self.peak,self.process.memory_info().rss)
        self.thread=threading.Thread(target=sample,daemon=True); self.thread.start(); return self
    def __exit__(self,*args):
        self.stop.set(); self.thread.join(); self.peak=max(self.peak,self.process.memory_info().rss)

def config(mm,fmt):
    # Read config directly, avoiding load_config() fallback writes.
    cfg=deepcopy(mm.DEFAULT_CONFIG)
    config_path = ROOT/'model_config.json'
    actual=json.loads(config_path.read_text(encoding='utf-8-sig')) if config_path.is_file() else {}
    cfg['base_extractor_id']=actual.get('base_extractor_id',cfg['base_extractor_id'])
    for tier in ('letters','syllables','words'): cfg[tier].update(actual.get(tier,{}))
    if cfg['base_extractor_id']!=BASE or cfg['words']['model_path']!=BASE:
        raise ValueError('This benchmark expects the thesis shared Wav2Vec/CTC model ID.')
    for tier,cat,layer in [('letters','singles',8),('syllables','pairs',12)]:
        t=cfg[tier]
        if int(t['layer'])!=layer: raise ValueError('Unexpected layer in model_config.json')
        t['type']='sklearn' if fmt=='pkl' else 'keras'
        t['model_path']=str(ROOT/f'model_mlp_{cat}.pkl' if fmt=='pkl' else next((p for p in (ROOT/f'external_models/model_mlp_{cat}.keras', ROOT/f'model_mlp_{cat}.keras') if p.is_file()), ROOT/f'external_models/model_mlp_{cat}.keras'))
        t['scaler_path']=str(ROOT/f'scaler_{cat}.pkl') if fmt=='pkl' else ''
        t['encoder_path']=str(ROOT/f'le_{cat}.pkl')
        for key in ('model_path','scaler_path','encoder_path'):
            if t[key] and not Path(t[key]).is_file(): raise FileNotFoundError(t[key])
    return cfg

def worker(fmt,rep,out):
    import psutil
    import torch
    import keras
    import model_manager as mm
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if keras.backend.backend()!='torch': raise RuntimeError('Keras backend must be torch')
    process=psutil.Process(); rss=lambda: process.memory_info().rss/1024**2
    cfg=config(mm,fmt)
    # Benchmark proposed final rules regardless of whether the user has yet edited the app.
    # Only modify module state temporarily, never write source/config/models.
    samples=select_samples()
    with threadpool_limits(limits=4), patch.object(mm,'load_config',side_effect=lambda:deepcopy(cfg)), patch.object(mm,'COARTICULATION_ALIASES',{}):
        before=rss()
        with RSSMonitor(process) as load_monitor:
            t=time.perf_counter(); engine=mm.ModularSpeechEngine(); load_ms=(time.perf_counter()-t)*1000
        after=rss()
        if engine.wav2vec_base is not engine.wav2vec_ctc.wav2vec2: raise RuntimeError('Shared backbone not active')
        row=dict(format=fmt,repeat=rep,load_ms=load_ms,rss_before_load_MiB=before,rss_after_load_MiB=after,
                 rss_load_peak_sampled_MiB=load_monitor.peak/1024**2)
        pred=[]
        if rep==1:
            with RSSMonitor(process) as inf_monitor:
                for cat,entries in samples.items():
                    for i,(p,label) in enumerate(entries):
                        # Time starts before evaluate's preprocessing and ends after decision.
                        with contextlib.redirect_stdout(io.StringIO()):
                            t=time.perf_counter(); result=engine.evaluate(str(p),label); elapsed=(time.perf_counter()-t)*1000
                        if i>=2:
                            pred.append(dict(format=fmt,category=cat,sample_id=f'{cat}_{i-1:02d}',elapsed_ms=elapsed))
                    print(f'{fmt} {cat}: {len(entries)-2} measured recordings',flush=True)
            row['rss_inference_peak_sampled_MiB']=inf_monitor.peak/1024**2
            row['rss_after_inference_MiB']=rss()
            save_csv(out/f'{fmt}_inference.csv',pred)
        else:
            row['rss_inference_peak_sampled_MiB']=''; row['rss_after_inference_MiB']=''
        row['source_sha256']=hashlib.sha256(Path(mm.__file__).read_bytes()).hexdigest()
        (out/f'{fmt}_load_{rep}.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
        if rep==1:
            (out/f'{fmt}_config.json').write_text(json.dumps(dict(backend=keras.backend.backend(),torch=str(torch.__version__),
                keras=keras.__version__,layers={t:cfg[t]['layer'] for t in ('letters','syllables')},thresholds={t:cfg[t]['min_conf'] for t in ('letters','syllables')},aliases_disabled=True,shared_backbone=True),indent=2),encoding='utf-8')
        print(f'{fmt} load {rep}: {load_ms:.1f} ms, RSS after {after:.1f} MiB',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',choices=['pkl','keras']);p.add_argument('--repeat',type=int);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.worker: worker(a.worker,a.repeat,a.out);return
    select_samples()
    out=ROOT/('full_pipeline_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    protocol=dict(status='in_progress',sample_seed=42,samples_per_category=30,warmups_per_category=2,load_repeats=3,threads=4,
        scope='Actual evaluate(): WAV file read, audio preprocessing, feature extraction, classification, CTC and final rules. Excludes microphone capture, UI and audio playback.',
        load='Fresh Python process per load; imports excluded; OS filesystem cache uncontrolled; no network.',
        ram='Process RSS, not system-wide memory; peak sampled every 20 ms, lower bound on actual instantaneous peak.',
        aliases='Disabled in memory only for both formats; all other rules unchanged. Source/config not modified.',
        limitations='Only known singles/pairs, no words or unknown syllables. Existing final trained heads used for performance only, not accuracy. Same recordings for both formats; fixed format order, not randomized. Timing generalizes only to measured hardware and software.')
    def write_protocol(): (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    write_protocol(); print('Results:',out,flush=True)
    for rep in range(1,4):
        for fmt in ('pkl','keras'):
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',fmt,'--repeat',str(rep),'--out',str(out)],cwd=ROOT,check=True)
    loads=[json.loads((out/f'{fmt}_load_{rep}.json').read_text()) for fmt in ('pkl','keras') for rep in range(1,4)]
    save_csv(out/'loading_and_ram.csv',loads)
    summary=[]
    for fmt in ('pkl','keras'):
        with (out/f'{fmt}_inference.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
        for cat in ('singles','pairs'):
            vals=[float(r['elapsed_ms']) for r in rows if r['category']==cat];assert len(vals)==30
            summary.append(dict(format=fmt,category=cat,n=len(vals),mean_ms=statistics.mean(vals),median_ms=statistics.median(vals),sd_ms=statistics.stdev(vals),min_ms=min(vals),max_ms=max(vals),load_median_ms=statistics.median(r['load_ms'] for r in loads if r['format']==fmt)))
    save_csv(out/'summary.csv',summary); protocol['status']='complete'; write_protocol()
    for r in summary: print(r)
    print('DONE. Results:',out)
if __name__=='__main__': main()
