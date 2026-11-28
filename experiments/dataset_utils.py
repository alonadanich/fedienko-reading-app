"""Filename contract: speaker_label_augmentation.wav (flat WAV corpus).
`noisy` is a legacy Gaussian-noise suffix, not part of the final thesis corpus.
Validation checks metadata, not audio identity or provenance.
"""
from pathlib import Path
import re
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def require_project_root():
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise RuntimeError(f'Run from project root: {PROJECT_ROOT}')

def new_output_dir(prefix):
    from datetime import datetime
    path = PROJECT_ROOT / 'experiment_runs' / (prefix + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    path.mkdir(parents=True, exist_ok=False)
    return path

AUGMENTATIONS = frozenset({'orig', 'pitchup', 'pitchdown', 'noisy_gauss',
                           'noisy_uniform', 'fast', 'slow', 'verynoisy', 'noisy'})
CATEGORIES = {1: 'singles', 2: 'pairs'}


def parse_filename(path):
    path = Path(path)
    if path.suffix.lower() != '.wav':
        raise ValueError(f'Not a WAV file: {path.name}')
    match = re.fullmatch(r'(?P<speaker>[^_\s]+)_(?P<label>[aouyimnslkAOUYIMNSLK]+)_(?P<aug>[a-zA-Z_]+)', path.stem)
    if match is None:
        raise ValueError(f'Expected speaker_label_augmentation.wav: {path.name}')
    speaker, label, aug = (match.group(k).lower() for k in ('speaker', 'label', 'aug'))
    if aug not in AUGMENTATIONS:
        raise ValueError(f'Unknown augmentation: {aug} ({path.name})')
    if len(label) not in CATEGORIES:
        raise ValueError(f'Expected one or two label characters: {path.name}')
    return speaker, label, aug, CATEGORIES[len(label)]


def scan_dataset(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    # Preserve the original directory iteration order when building a cache.
    # Existing cached row order is left unchanged.
    entries = []
    seen = set()
    errors = []
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() != '.wav':
            continue
        try:
            speaker, label, aug, cat = parse_filename(path)
            key = (speaker, label, aug)
            if key in seen:
                raise ValueError(f'Duplicate normalized recording: {path.name}')
            seen.add(key)
            entries.append((path, speaker, label, aug, cat))
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError('Invalid filenames (first 20):\n' + '\n'.join(errors[:20]))
    if not entries:
        raise ValueError('No WAV files found')
    originals = {(s, l) for _, s, l, a, _ in entries if a == 'orig'}
    if any((s, l) not in originals for _, s, l, _, _ in entries):
        raise ValueError('Some augmented recordings have no matching original')
    return entries


