"""Layer benchmark with explicit dataset filename and cache validation.

Default: read the existing trusted local cache; do not overwrite it.
--validate-only: check names and cache without training.
--rebuild-cache: build a NEW cache (specify --cache for a new path).
Filename contract: speaker_label_augmentation.wav, no underscores in
speaker or label. Augmentation may contain underscores.
"""
import argparse
from collections import Counter
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = 'anton-l/wav2vec2-large-xlsr-53-ukrainian'
LAYERS = (8, 12, 16, 20)
SAMPLE_RATE = 16000
TRIM_TOP_DB = 20
TEMPORAL_SEGMENTS = 3
HIDDEN_SIZE = 1024  # XLSR-53 large hidden representation
N_SPLITS = 5
SEED = 42
SVM_C = 10.0
MLP_HIDDEN = (256,)
MLP_MAX_ITER = 300
from dataset_utils import parse_filename, scan_dataset, CATEGORIES

def validate_cache(data, entries):
    import numpy as np
    expected = {cat: Counter((s, l) for _, s, l, _, c in entries if c == cat)
                for cat in CATEGORIES.values()}
    for cat in CATEGORIES.values():
        d = data[cat]
        y, groups = np.asarray(d['y']), np.asarray(d['groups'])
        if y.ndim != 1 or groups.ndim != 1 or len(y) != len(groups) or not len(y):
            raise ValueError(f'{cat}: invalid labels/groups')
        if Counter(zip(groups.tolist(), y.tolist())) != expected[cat]:
            raise ValueError(f'{cat}: cache labels/groups do not match dataset filename counts')
        if len(np.unique(groups)) < N_SPLITS:
            raise ValueError(f'{cat}: too few speakers for GroupKFold')
        dims = set()
        for layer in LAYERS:
            x = np.asarray(d['X'][layer])
            if x.ndim != 2 or len(x) != len(y) or not x.shape[1] or not np.isfinite(x).all():
                raise ValueError(f'{cat} L{layer}: invalid features')
            dims.add(x.shape[1])
        if len(dims) != 1:
            raise ValueError(f'{cat}: inconsistent feature dimensions')
        print(f'{cat}: {len(y)} recordings, {len(np.unique(y))} classes, '
              f'{len(np.unique(groups))} speakers; feature dimensions: {dims}')
    sd = data['singles']['X'][LAYERS[0]].shape[1]
    pd = data['pairs']['X'][LAYERS[0]].shape[1]
    if sd != HIDDEN_SIZE or pd != HIDDEN_SIZE * TEMPORAL_SEGMENTS:
        raise ValueError('Temporal pooling dimensions do not match mean pooling')


def extract(entries):
    import librosa
    import numpy as np
    import torch
    from transformers import Wav2Vec2Processor, Wav2Vec2Model
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
    model = Wav2Vec2Model.from_pretrained(MODEL_ID)
    model.eval()
    data = {cat: {'X': {l: [] for l in LAYERS}, 'y': [], 'groups': []}
            for cat in CATEGORIES.values()}
    for i, (path, speaker, label, aug, cat) in enumerate(entries, 1):
        try:
            speech, _ = librosa.load(path, sr=SAMPLE_RATE)
            speech, _ = librosa.effects.trim(speech, top_db=TRIM_TOP_DB)
            speech = librosa.util.normalize(speech)
            if not len(speech) or not np.isfinite(speech).all() or not np.any(speech):
                raise ValueError('Empty, silent or non-finite recording')
            inputs = processor(speech, sampling_rate=SAMPLE_RATE, return_tensors='pt', padding=True)
            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True)
            # Commit all layers together only after successful extraction.
            vectors = {}
            for layer in LAYERS:
                features = outputs.hidden_states[layer].squeeze(0)
                if cat == 'pairs':
                    if features.shape[0] < TEMPORAL_SEGMENTS:
                        features = features.repeat(TEMPORAL_SEGMENTS, 1)
                    chunks = torch.tensor_split(features, TEMPORAL_SEGMENTS, dim=0)
                    vector = torch.cat([c.mean(dim=0) for c in chunks]).cpu().numpy()
                else:
                    vector = features.mean(dim=0).cpu().numpy()
                if not np.isfinite(vector).all():
                    raise ValueError('Non-finite embedding')
                vectors[layer] = vector
            for layer, vector in vectors.items():
                data[cat]['X'][layer].append(vector)
            data[cat]['y'].append(label)
            data[cat]['groups'].append(speaker)
        except Exception as exc:
            raise RuntimeError(f'Extraction failed: {path.name}') from exc
        if i % 100 == 0 or i == len(entries):
            print(f'Processed {i}/{len(entries)}', flush=True)
    for cat in CATEGORIES.values():
        d = data[cat]
        d['y'], d['groups'] = np.asarray(d['y']), np.asarray(d['groups'])
        d['X'] = {l: np.asarray(v) for l, v in d['X'].items()}
    return data


def evaluate(data, jobs):
    import csv
    from dataset_utils import new_output_dir
    all_rows = []
    import numpy as np
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.svm import SVC
    from sklearn.neural_network import MLPClassifier
    models = {'SVM (RBF)': SVC(kernel='rbf', C=SVM_C, class_weight='balanced', random_state=SEED),
              'MLP (NeuNet)': MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, max_iter=MLP_MAX_ITER, random_state=SEED)}
    gkf = GroupKFold(n_splits=N_SPLITS)
    for cat in CATEGORIES.values():
        d = data[cat]
        y = LabelEncoder().fit_transform(d['y'])
        groups = d['groups']
        splits = list(gkf.split(d['X'][LAYERS[0]], y, groups))
        for tr, te in splits:
            if set(groups[tr]) & set(groups[te]):
                raise RuntimeError('Speaker leakage')
        results = []
        for layer in LAYERS:
            for name, clf in models.items():
                pipe = Pipeline([('scaler', StandardScaler()), ('classifier', clf)])
                scores = cross_val_score(pipe, d['X'][layer], y, groups=groups, cv=splits,
                                         n_jobs=jobs, error_score='raise', scoring='accuracy')
                mean = float(np.mean(scores)*100)
                if not np.isfinite(mean):
                    raise ValueError('Non-finite CV score')
                results.append((mean, layer, name))
                all_rows.append(dict(category=cat, layer=layer, model=name, accuracy_pct=mean, sd_pct=float(np.std(scores, ddof=1)*100)))
                print(f'{cat} L{layer} + {name}: {mean:.2f}%')
        mean, layer, name = max(results, key=lambda row: row[0])
        print(f'BEST {cat}: L{layer} + {name} ({mean:.2f}%)')

    out = new_output_dir('layer_benchmark')
    with (out/'scores.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0])); w.writeheader(); w.writerows(all_rows)
    print('Results:', out)


def main():
    import joblib
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'dataset_augmented')
    parser.add_argument('--cache', type=Path, default=ROOT/'features_layers_cache.pkl')
    parser.add_argument('--jobs', type=int, default=-1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validate-only', action='store_true')
    mode.add_argument('--rebuild-cache', action='store_true')
    args = parser.parse_args()
    entries = scan_dataset(args.data_dir)
    if args.rebuild_cache:
        if args.cache.exists():
            raise FileExistsError('Refusing to overwrite existing cache; choose a new --cache path')
        data = extract(entries)
        validate_cache(data, entries)
        with args.cache.open('xb') as f:
            joblib.dump(data, f)
    else:
        if not args.cache.is_file():
            raise FileNotFoundError('Cache missing; use --rebuild-cache with a new path')
        data = joblib.load(args.cache)  # Trusted local pickle only.
        validate_cache(data, entries)
    if args.validate_only:
        print('VALIDATION PASSED (names, counts, shapes; not audio content provenance).')
    else:
        evaluate(data, args.jobs)


if __name__ == '__main__':
    main()
