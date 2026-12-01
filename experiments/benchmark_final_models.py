# -*- coding: utf-8 -*-
"""Read-only comparison of saved sklearn and Keras MLP heads.
Run from the project directory. Only a new results directory is written.
Use only trusted local pickle files.
"""
import os
os.environ['KERAS_BACKEND'] = 'torch'

import csv
import json
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

import joblib
import keras
import numpy as np
import torch
from threadpoolctl import threadpool_limits, threadpool_info

ROOT = Path(__file__).resolve().parents[1]
N_LOAD = 5
N_WARMUP = 10
N_TIMES = 100
BATCH = 128
THREADS = 4
ATOL = 1e-5
RTOL = 1e-5


def required(*paths):
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError('Не знайдено: ' + ' або '.join(map(str, paths)))


def size_bytes(paths):
    return sum(p.stat().st_size for p in paths)


def stats(values):
    return {'mean': statistics.mean(values), 'median': statistics.median(values),
            'std': statistics.stdev(values), 'min': min(values), 'max': max(values)}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_category(data, cat, layer, dim, nclasses, nrows, timing_rows, load_rows):
    model = required(ROOT / f'model_mlp_{cat}.pkl')
    scaler = required(ROOT / f'scaler_{cat}.pkl')
    encoder = required(ROOT / f'le_{cat}.pkl')
    ke_file = required(ROOT / 'external_models' / f'model_mlp_{cat}.keras',
                       ROOT / f'model_mlp_{cat}.keras')
    # Application uses the root label encoder for both formats (model_config.json).
    # If there is a copied encoder next to Keras, verify its class order too.
    copied_encoder = ke_file.parent / encoder.name
    if copied_encoder.is_file() and copied_encoder != encoder:
        if not np.array_equal(joblib.load(encoder).classes_, joblib.load(copied_encoder).classes_):
            raise ValueError(f'{cat}: порядок класів у копії LabelEncoder відрізняється')
    x = np.asarray(data[cat]['X'][layer])
    if x.shape != (nrows, dim) or not np.isfinite(x).all():
        raise ValueError(f'{cat}: неочікувана форма або нечислові ознаки: {x.shape}')
    if len(data[cat]['y']) != nrows:
        raise ValueError(f'{cat}: неправильна кількість міток')

    def load_pkl():
        return joblib.load(model), joblib.load(scaler), joblib.load(encoder)

    def load_keras():
        return keras.models.load_model(ke_file, compile=False, safe_mode=True), joblib.load(encoder)

    loaders = {'PKL': load_pkl, 'Keras': load_keras}
    # First load each format before measuring; imports and cold process startup excluded.
    for loader in loaders.values():
        obj = loader()
        del obj
    load_times = {k: [] for k in loaders}
    for i in range(N_LOAD):
        order = ['PKL', 'Keras'] if i % 2 == 0 else ['Keras', 'PKL']
        for fmt in order:
            t = time.perf_counter()
            obj = loaders[fmt]()
            elapsed = time.perf_counter() - t
            load_times[fmt].append(elapsed)
            load_rows.append({'category': cat, 'format': fmt, 'repeat': i + 1, 'seconds': elapsed})
            del obj
    clf, sc, le = load_pkl()
    km, kle = load_keras()
    if (clf.n_features_in_ != dim or sc.n_features_in_ != dim or
        tuple(km.input_shape[1:]) != (dim,) or int(km.output_shape[-1]) != nclasses):
        raise ValueError(f'{cat}: розмірність моделей не відповідає кешу')
    if not (np.array_equal(le.classes_, kle.classes_) and len(le.classes_) == nclasses and
            np.array_equal(clf.classes_, np.arange(nclasses)) and
            np.array_equal(np.unique(data[cat]['y']), le.classes_)):
        raise ValueError(f'{cat}: класи або порядок виходів не відповідають кешу')

    def pkl_predict(v):
        return clf.predict_proba(sc.transform(v))

    def keras_predict(v):
        # Same inference API as model_manager.py; scaler is folded into Keras weights.
        return np.asarray(km.predict(v.astype(np.float32, copy=False), verbose=0))

    print(f'\n=== {cat.upper()} | L{layer} | {x.shape} ===', flush=True)
    print('Keras:', ke_file, flush=True)
    p = np.concatenate([pkl_predict(x[i:i+BATCH]) for i in range(0, len(x), BATCH)])
    q = np.concatenate([keras_predict(x[i:i+BATCH]) for i in range(0, len(x), BATCH)])
    if p.shape != q.shape or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError(f'{cat}: неправильна форма або нечислові прогнози')
    diff = np.abs(p - q)
    top1 = np.argmax(p, axis=1) == np.argmax(q, axis=1)
    top3p = np.sort(np.argsort(-p, axis=1)[:, :3], axis=1)
    top3q = np.sort(np.argsort(-q, axis=1)[:, :3], axis=1)
    top3 = np.all(top3p == top3q, axis=1)
    equivalent = {'category': cat, 'samples': len(x), 'classes': nclasses,
                  'max_abs_diff': float(diff.max()), 'mean_abs_diff': float(diff.mean()),
                  'top1_agreement_pct': float(top1.mean()*100),
                  'top1_mismatch_count': int((~top1).sum()),
                  'top3_set_agreement_pct': float(top3.mean()*100),
                  'allclose': bool(np.allclose(p, q, atol=ATOL, rtol=RTOL)),
                  'atol': ATOL, 'rtol': RTOL}
    print(json.dumps(equivalent, ensure_ascii=False, indent=2), flush=True)

    predict = {'PKL': pkl_predict, 'Keras': keras_predict}
    # Identical cached vectors for both formats; alternating order reduces order bias.
    rng = np.random.default_rng(42)
    indices = rng.choice(len(x), size=N_TIMES, replace=False)
    for idx in indices[:N_WARMUP]:
        for fn in predict.values():
            fn(x[idx:idx+1])
    times = {k: [] for k in predict}
    for i, idx in enumerate(indices):
        v = x[idx:idx+1]
        order = ['PKL', 'Keras'] if i % 2 == 0 else ['Keras', 'PKL']
        for fmt in order:
            t = time.perf_counter()
            predict[fmt](v)
            elapsed = (time.perf_counter() - t) * 1000
            times[fmt].append(elapsed)
            timing_rows.append({'category': cat, 'format': fmt, 'repeat': i+1,
                                'cache_index': int(idx), 'milliseconds': elapsed})
    rows = []
    for fmt, files in [('PKL', [model, scaler, encoder]), ('Keras', [ke_file, encoder])]:
        b = size_bytes(files)
        row = {'category': cat, 'format': fmt, 'bytes': b, 'MiB': b/1024**2,
               'load_repeats': N_LOAD, 'warmup': N_WARMUP, 'predict_repeats': N_TIMES}
        row.update({'load_s_'+k: v for k,v in stats(load_times[fmt]).items()})
        row.update({'predict_ms_'+k: v for k,v in stats(times[fmt]).items()})
        rows.append(row)
        print(f'{fmt}: {row["MiB"]:.4f} MiB | '
              f'load median {row["load_s_median"]:.6f} s | '
              f'predict median {row["predict_ms_median"]:.4f} ms | '
              f'mean {row["predict_ms_mean"]:.4f} ms | SD {row["predict_ms_std"]:.4f} ms', flush=True)
    return rows, equivalent


def main():
    if keras.backend.backend() != 'torch':
        raise RuntimeError('Keras backend is not torch')
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    print(f'Keras backend: {keras.backend.backend()} | torch: {torch.__version__} | threads: {THREADS}', flush=True)
    print('Завантаження кешу (тільки читання)...', flush=True)
    data = joblib.load(required(ROOT / 'features_layers_cache.pkl'))
    timing_rows, load_rows, summary, equivalence = [], [], [], []
    with threadpool_limits(limits=THREADS):
        pools = threadpool_info()
        for cfg in [('singles',8,1024,10,910), ('pairs',12,3072,53,4818)]:
            rows, eq = run_category(data, *cfg, timing_rows, load_rows)
            summary.extend(rows)
            equivalence.append(eq)
    out = ROOT / ('benchmark_results_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    write_csv(out/'head_benchmark.csv', summary)
    write_csv(out/'prediction_times.csv', timing_rows)
    write_csv(out/'loading_times.csv', load_rows)
    write_csv(out/'equivalence.csv', equivalence)
    (out/'protocol.json').write_text(json.dumps({'scope':'MLP heads only; cached acoustic features; no Wav2Vec or CTC',
        'backend': keras.backend.backend(), 'keras': keras.__version__, 'torch':str(torch.__version__),
        'threads':THREADS, 'threadpools':pools, 'seed':42,
        'load':'warm process and OS cache; model, scaler if separate, encoder; no framework imports',
        'predict':'batch size 1; scaler for PKL; keras.predict for Keras; warm-up excluded',
        'equivalence':'all cached vectors; batch 128; not independent test accuracy',
        'size':'serialized head components including label encoder; excludes backbone'}, ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nГотово. Результати:', out, flush=True)
    print('Надішли head_benchmark.csv, equivalence.csv та protocol.json.', flush=True)


if __name__ == '__main__':
    main()
