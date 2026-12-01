"""Speaker-disjoint verification experiment on original WAVs; no model/config writes."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '4'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

from pathlib import Path
from datetime import datetime
from contextlib import redirect_stdout
from unittest.mock import patch
import hashlib
import io
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from dataset_utils import parse_filename
DATA = ROOT / 'dataset_augmented'
CACHE = ROOT / 'features_layers_cache.pkl'
BASE = 'anton-l/wav2vec2-large-xlsr-53-ukrainian'
CONFIG = {
    'singles': dict(tier='letters', layer=8, dim=1024, classes=10, n=910, params=dict(
        hidden_layer_sizes=(256,), activation='relu', alpha=0.0001, max_iter=300,
        early_stopping=False, random_state=42, solver='adam')),
    'pairs': dict(tier='syllables', layer=12, dim=3072, classes=53, n=4818, params=dict(
        hidden_layer_sizes=(512, 256, 128), activation='tanh', alpha=0.1, max_iter=400,
        early_stopping=True, validation_fraction=0.1, random_state=42, solver='adam')),
}
METHODS = ('top1', 'top3', 'hybrid')


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def find_originals(data):
    checked(DATA.is_dir(), 'Missing directory: dataset_augmented')
    orig = {cat: {} for cat in CONFIG}
    for path in sorted(DATA.iterdir()):
        if not path.is_file() or path.suffix.lower() != '.wav':
            continue
        speaker, label, augmentation, cat = parse_filename(path)
        if augmentation != 'orig':
            continue
        key = (speaker, label)
        checked(key not in orig[cat], f'Duplicate original: {path.name}')
        orig[cat][key] = path
    for cat, spec in CONFIG.items():
        d = data[cat]
        X = np.asarray(d['X'][spec['layer']])
        y = np.asarray(d['y']).astype(str)
        g = np.asarray(d['groups']).astype(str)
        checked(X.shape == (spec['n'], spec['dim']) and len(y) == len(g) == len(X), f'{cat}: unexpected cache shape')
        checked(np.isfinite(X).all(), f'{cat}: nonfinite features')
        checked(len(set(y)) == spec['classes'] and len(set(g)) == 13, f'{cat}: unexpected labels/groups')
        expected = {(s, c) for s in set(g) for c in set(y)}
        checked(set(zip(g, y)) == expected, f'{cat}: missing speaker-class combinations in cache')
        checked(set(orig[cat]) == expected, f'{cat}: original WAVs do not match cache speaker/class keys; expected {len(expected)}, found {len(orig[cat])}')
    return orig


def read_cfg(mm):
    path = ROOT / 'model_config.json'
    checked(path.is_file(), 'Missing model_config.json')
    cfg = json.loads(json.dumps(mm.DEFAULT_CONFIG))
    saved = json.loads(path.read_text(encoding='utf-8-sig'))
    cfg['base_extractor_id'] = saved.get('base_extractor_id', cfg['base_extractor_id'])
    for tier in ('letters', 'syllables', 'words'):
        cfg[tier].update(saved.get(tier, {}))
    checked(cfg['base_extractor_id'] == BASE and cfg['words']['model_path'] == BASE,
            'Base/CTC differs from thesis configuration. Check model_config.json; do not change it blindly.')
    for spec in CONFIG.values():
        checked(int(cfg[spec['tier']]['layer']) == spec['layer'], 'Configured layer differs from thesis')
    return cfg


def get_engine(mm, cfg):
    # Avoid constructor/reload_models: it may write config or load full-data MLPs.
    engine = mm.ModularSpeechEngine.__new__(mm.ModularSpeechEngine)
    engine.cfg = cfg
    engine.feature_extractor = mm.Wav2Vec2FeatureExtractor.from_pretrained(BASE, local_files_only=True)
    engine.ctc_processor = mm.Wav2Vec2Processor.from_pretrained(BASE, local_files_only=True)
    engine.wav2vec_ctc = mm.Wav2Vec2ForCTC.from_pretrained(BASE, local_files_only=True).cpu().eval()
    engine.wav2vec_base = engine.wav2vec_ctc.wav2vec2
    return engine


def replay_trials(mm, cfg, known, tier, ranked, heard, truth):
    """Call actual evaluate() with deterministic precomputed neural outputs; no duplicated rules."""
    replay = mm.ModularSpeechEngine.__new__(mm.ModularSpeechEngine)
    replay.cfg = cfg
    replay.tiers = {'letters': {}, 'syllables': {}}
    replay.tiers[tier] = {'known_cyr': set(known)}
    replay.feature_extractor = lambda *a, **k: None
    def predict(name, inputs):
        checked(name == tier, 'Unexpected route during verification')
        return ranked
    replay._predict_ranked = predict
    replay._decode_ctc_raw = lambda speech: heard
    top1 = ranked[0][0]
    top3 = {label for label, score in ranked[:3]}
    result = []
    # Only substitute neural outputs and audio preprocessing; execute real decision method.
    with patch.object(mm, 'preprocess_mic_audio', return_value=None), redirect_stdout(io.StringIO()):
        for target in known:
            accept, _, _ = replay.evaluate('unused.wav', target, alt_targets=None)
            result.append(dict(target=target, positive=int(target == truth),
                               reverse_case=int(len(target)==2 and target != truth and target[::-1]==truth),
                               alias_case=int(target != truth and truth in mm.COARTICULATION_ALIASES.get(target, set())),
                               top1=int(top1 == target), top3=int(target in top3), hybrid=int(bool(accept))))
    return result


def compute_scores(df):
    result = []
    pos = df['positive'].to_numpy(dtype=bool)
    for method in METHODS:
        accepted = df[method].to_numpy(dtype=bool)
        tp = int((pos & accepted).sum()); fn = int((pos & ~accepted).sum())
        fp = int((~pos & accepted).sum()); tn = int((~pos & ~accepted).sum())
        reverse = df['reverse_case'].to_numpy(dtype=bool)
        alias = df['alias_case'].to_numpy(dtype=bool)
        result.append(dict(method=method, TP=tp, FN=fn, FP=fp, TN=tn,
                           positive_n=tp+fn, negative_n=fp+tn,
                           FAR_pct=100*fp/(fp+tn) if fp+tn else np.nan,
                           FRR_pct=100*fn/(fn+tp) if fn+tp else np.nan,
                           reverse_n=int(reverse.sum()), reverse_FP=int((reverse & accepted).sum()),
                           alias_n=int(alias.sum()), alias_FP=int((alias & accepted).sum())))
    return result


def run_category(mm, engine, cfg, data, originals, category, out):
    spec = CONFIG[category]
    d = data[category]
    X = np.asarray(d['X'][spec['layer']]); y = np.asarray(d['y']).astype(str); g = np.asarray(d['groups']).astype(str)
    to_cyr = lambda s: mm.clean_text(mm.to_cyrillic(s))
    names = sorted(set(y)); known = [to_cyr(s) for s in names]
    checked(len(set(known)) == len(names) and all(len(s)==(1 if category=='singles' else 2) for s in known), 'Invalid normalized classes')
    anon = {s: f'S{i:02d}' for i,s in enumerate(sorted(set(g)),1)}
    rows = []; recordings = []; fold_rows = []; splits = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, g),1):
        train_g = set(g[tr]); test_g = set(g[te]); checked(not train_g & test_g, 'Speaker overlap')
        model = Pipeline([('scaler',StandardScaler()), ('mlp',MLPClassifier(**spec['params']))])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.fit(X[tr],y[tr])
        checked(list(model.classes_) == names, 'Unexpected class order')
        split = dict(category=category, fold=fold, train_speakers=sorted(anon[s] for s in train_g),
                     test_speakers=sorted(anon[s] for s in test_g), train_cached_n=len(tr),
                     test_cached_n=len(te), n_iter=int(model.named_steps['mlp'].n_iter_),
                     warnings=[str(w.message) for w in caught])
        splits.append(split)
        pending = sorted((key,path) for key,path in originals.items() if key[0] in test_g)
        print(f'{category} fold {fold}: {len(pending)} original WAVs, training vectors={len(tr)}',flush=True)
        current = []
        for idx, ((speaker,label), path) in enumerate(pending,1):
            # Same preprocessing and Wav2Vec methods as actual application.
            speech = mm.preprocess_mic_audio(str(path), sr=16000)
            inputs = engine.feature_extractor(speech,sampling_rate=16000,return_tensors='pt',padding=True)
            emb = engine._extract_embedding(inputs, spec['layer'], temporal_pool=(category=='pairs'))
            checked(emb.shape == (spec['dim'],) and np.isfinite(emb).all(), f'Invalid embedding {category} {anon[speaker]} {label}')
            prob = model.predict_proba(emb.reshape(1,-1))[0]
            checked(np.isfinite(prob).all(), 'Nonfinite probabilities')
            ranked = [(known[i], float(prob[i]*100.0)) for i in np.argsort(prob)[::-1]]
            heard = engine._decode_ctc_raw(speech)
            truth = to_cyr(label)
            rid = f'{category}_{anon[speaker]}_{label}'
            recordings.append(dict(category=category,fold=fold,speaker=anon[speaker],record_id=rid,true_label=truth,
                                   top1=ranked[0][0],top1_score=ranked[0][1],top2=ranked[1][0],top2_score=ranked[1][1],
                                   top3=ranked[2][0],top3_score=ranked[2][1],ctc=heard))
            for trial in replay_trials(mm,cfg,known,spec['tier'],ranked,heard,truth):
                current.append(dict(category=category,fold=fold,speaker=anon[speaker],record_id=rid,true_label=truth,**trial))
            if idx % 25 == 0 or idx == len(pending):
                print(f'  {idx}/{len(pending)} originals',flush=True)
        rows.extend(current)
        df = pd.DataFrame(current)
        for rec in compute_scores(df):
            fold_rows.append(dict(category=category,fold=fold,**rec))
            print(f'  {rec["method"]}: FAR={rec["FAR_pct"]:.3f}% FRR={rec["FRR_pct"]:.3f}%',flush=True)
        # Write partial progress under new results folder only.
        pd.DataFrame(rows).to_csv(out/f'{category}_trials.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(recordings).to_csv(out/f'{category}_recordings.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(fold_rows).to_csv(out/f'{category}_folds.csv',index=False)
        (out/f'{category}_splits.json').write_text(json.dumps(splits,indent=2),encoding='utf-8')
    df = pd.DataFrame(rows); folds = pd.DataFrame(fold_rows)
    checked(len(recordings)==13*len(known) and len(df)==len(recordings)*len(known) and df.positive.sum()==len(recordings), 'Unexpected trial count')
    summary = []
    for rec in compute_scores(df):
        sub = folds[folds.method==rec['method']]
        summary.append(dict(category=category,**rec,FAR_fold_mean_pct=sub.FAR_pct.mean(),FAR_fold_sd_pp=sub.FAR_pct.std(ddof=1),
                            FRR_fold_mean_pct=sub.FRR_pct.mean(),FRR_fold_sd_pp=sub.FRR_pct.std(ddof=1)))
    targets=[]
    for target, sub in df.groupby('target'):
        for rec in compute_scores(sub):
            targets.append(dict(category=category,target=target,**rec))
    pd.DataFrame(targets).to_csv(out/f'{category}_targets.csv',index=False,encoding='utf-8-sig')
    return summary


def main():
    import model_manager as mm
    import torch
    import transformers
    torch.set_num_threads(4)
    cfg = read_cfg(mm)
    print('Reading trusted local feature cache...',flush=True)
    data = joblib.load(CACHE)
    originals = find_originals(data)
    print('Original WAVs: singles=130, pairs=689. Loading local Wav2Vec/CTC...',flush=True)
    engine = get_engine(mm,cfg)
    out = ROOT / ('far_frr_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    protocol = dict(status='in_progress', source_sha256=hashlib.sha256(Path(mm.__file__).read_bytes()).hexdigest(),
                    model_id=BASE, sklearn=sklearn.__version__, torch=torch.__version__, transformers=transformers.__version__,
                    threads=4, config=CONFIG, runtime_thresholds={t:cfg[t]['min_conf'] for t in ('letters','syllables')},
                    aliases={k:sorted(v) for k,v in mm.COARTICULATION_ALIASES.items()},
                    test='Only *_orig.wav, all known same-category targets, strict exact label ground truth',
                    train='Existing features_layers_cache.pkl, fixed MLP hyperparameters, StandardScaler fit inside each fold',
                    cv='GroupKFold(5) on cached groups; no outer speaker overlap; hyperparameters previously selected on same corpus',
                    inference='Actual model_manager preprocessing, feature extraction and CTC; temporary sklearn fold heads; actual evaluate() replay with cached ranked/CTC outputs, alt_targets=None',
                    limitations='Not live recording or pedagogical evaluation; no words/unknown syllables/fuzzy matching or exercise-specific alt_targets; training cache uses different preprocessing; inner pairs early stopping not group-aware; correlated trials; no independent dataset',
                    units='FAR/FRR percentages, SD percentage points; pooled and fold averages reported')
    def write_protocol():
        (out/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    write_protocol()
    print('Results folder:',out,flush=True)
    rows=[]
    with threadpool_limits(limits=4):
        for cat in CONFIG:
            rows.extend(run_category(mm,engine,cfg,data,originals[cat],cat,out))
            pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    protocol['status']='complete'; write_protocol()
    print(pd.DataFrame(rows)[['category','method','TP','FN','FP','TN','FAR_pct','FRR_pct']].to_string(index=False))
    print('DONE. Results:',out,flush=True)

if __name__ == '__main__':
    main()
