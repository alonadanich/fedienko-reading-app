"""Evaluate fixed MLP configurations with speaker-disjoint CV; never overwrite models."""
import os
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '4'

from pathlib import Path
from datetime import datetime
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    'singles': (8, 910, 1024, 10, dict(hidden_layer_sizes=(256,), activation='relu', alpha=0.0001,
                max_iter=300, early_stopping=False, random_state=42, solver='adam')),
    'pairs': (12, 4818, 3072, 53, dict(hidden_layer_sizes=(512,256,128), activation='tanh', alpha=0.1,
                max_iter=400, early_stopping=True, validation_fraction=0.1, random_state=42, solver='adam')),
}


def metrics(y, prob, labels):
    pred = labels[np.argmax(prob, axis=1)]
    # Deterministic tie breaking; evaluate membership in three highest scores.
    top3 = labels[np.argsort(-prob, axis=1, kind='stable')[:, :3]]
    result = {'accuracy': accuracy_score(y, pred),
              'top3_accuracy': np.mean(np.any(top3 == y[:, None], axis=1))}
    for avg in ('macro', 'weighted'):
        p,r,f,_ = precision_recall_fscore_support(y, pred, labels=labels, average=avg, zero_division=0)
        result.update({f'{avg}_precision': p, f'{avg}_recall': r, f'{avg}_f1': f})
    return result, pred


def evaluate(category, data, config, out):
    layer, n, dim, k, params = config
    X = np.asarray(data['X'][layer])
    y = LabelEncoder().fit_transform(data['y'])
    names = LabelEncoder().fit(data['y']).classes_
    groups = np.asarray(data['groups'])
    assert X.shape == (n,dim) and len(y) == len(groups) == n
    assert len(names) == k and len(np.unique(groups)) == 13
    assert np.isfinite(X).all()
    labels = np.arange(k)
    oof = np.full((n,k), np.nan)
    fold_ids = np.zeros(n, dtype=int)
    records, splits = [], []
    pipe = Pipeline([('scaler', StandardScaler()), ('mlp', MLPClassifier(**params))])
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X,y,groups), 1):
        train_g, test_g = set(groups[tr]), set(groups[te])
        assert not train_g & test_g
        assert np.array_equal(np.unique(y[tr]), labels)
        assert np.array_equal(np.unique(y[te]), labels)
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model = clone(pipe).fit(X[tr],y[tr])
        prob = model.predict_proba(X[te])
        assert np.array_equal(model.classes_,labels)
        assert np.isfinite(prob).all()
        assert not fold_ids[te].any()
        oof[te] = prob
        fold_ids[te] = fold
        scores,_ = metrics(y[te],prob,labels)
        rec = {'category':category,'fold':fold,'train_n':len(tr),'test_n':len(te),
               'train_speakers':len(train_g),'test_speakers':len(test_g),'speaker_overlap':0,
               **scores,'n_iter':model.named_steps['mlp'].n_iter_,
               'elapsed_s':time.perf_counter()-start,'warnings':' | '.join(str(w.message) for w in caught)}
        records.append(rec)
        # Anonymous speaker IDs within category; no names in output.
        speaker_map = {g:f'S{i:02d}' for i,g in enumerate(sorted(set(groups)),1)}
        splits.append({'fold':fold,'train_speakers':sorted(speaker_map[g] for g in train_g),
                       'test_speakers':sorted(speaker_map[g] for g in test_g)})
        print(f'{category} fold {fold}: Accuracy={scores["accuracy"]*100:.2f}% | Macro F1={scores["macro_f1"]:.4f} | Top-3={scores["top3_accuracy"]*100:.2f}%',flush=True)
        if rec['warnings']:
            print('Warnings:',rec['warnings'],flush=True)
    assert np.isfinite(oof).all() and (fold_ids>0).all()
    overall,pred = metrics(y,oof,labels)
    df = pd.DataFrame(records)
    keys = list(overall)
    summary = [{'category':category,'metric':key,'fold_mean':df[key].mean(),
                'fold_sd_sample':df[key].std(ddof=1),'pooled_oof':overall[key]} for key in keys]
    df.to_csv(out/f'{category}_folds.csv',index=False)
    pd.DataFrame(confusion_matrix(y,pred,labels=labels),index=names,columns=names).to_csv(out/f'{category}_confusion_matrix.csv',index_label='true_label')
    pd.DataFrame(classification_report(y,pred,labels=labels,target_names=names,output_dict=True,zero_division=0)).T.to_csv(out/f'{category}_classification_report.csv',index_label='class')
    (out/f'{category}_splits.json').write_text(json.dumps(splits,indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    return summary


def main():
    cache = ROOT/'features_layers_cache.pkl'
    if not cache.is_file():
        raise FileNotFoundError(cache)
    # Only load your own trusted pickle file.
    data = joblib.load(cache)
    out = ROOT/('final_cv_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    protocol = {'sklearn':sklearn.__version__,'numpy':np.__version__, 'threads_limit':4,
                'cv':'GroupKFold(n_splits=5), default shuffle=False; scaler fit within fold',
                'scope':'Fixed configurations selected using this corpus; not nested CV or an independent test',
                'test_data':'All cached original and augmented vectors; cache has no filename/augmentation identifier',
                'early_stopping':'Pairs: internal validation is not speaker-grouped; outer test speakers remain disjoint',
                'metrics':'Fractions, not percentages; sample SD across folds; pooled OOF separately',
                'config':{cat:cfg[-1] for cat,cfg in CONFIG.items()}}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    rows=[]
    with threadpool_limits(limits=4):
        for cat,cfg in CONFIG.items():
            rows.extend(evaluate(cat,data[cat],cfg,out))
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    print('\nResults:',out)

if __name__ == '__main__':
    main()
