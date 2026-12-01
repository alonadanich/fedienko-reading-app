"""Create a NEW corpus using the thesis augmentation recipe.
Historical recordings remain untouched. Fixed seed for future runs only;
original noise seed was not recorded, so byte-identical reproduction is not claimed.
"""
import argparse
from pathlib import Path
from dataset_utils import PROJECT_ROOT, parse_filename

SAMPLE_RATE = 16000
PITCH_STEPS = 2
NOISE_FACTOR = 0.005
FALLBACK_NOISE = 0.01
MIN_STRETCH_SECONDS = 0.25
FAST_RATE = 1.15
SLOW_RATE = 0.85
DEFAULT_SEED = 42


def main():
    import librosa
    import soundfile as sf
    import numpy as np
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=PROJECT_ROOT/'dataset')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=DEFAULT_SEED)
    args=p.parse_args()
    files=sorted(args.input.rglob('*.wav'))
    if not files:
        raise FileNotFoundError('No original WAVs in input')
    sources={}
    for path in files:
        base=path.stem if '_' in path.stem else f'{path.parent.name}_{path.stem}'
        speaker,label,_,_=parse_filename(base+'_orig.wav')
        key=f'{speaker}_{label}'
        if key in sources:
            raise ValueError(f'Duplicate source: {key}')
        sources[key]=path
    args.output.mkdir(parents=True, exist_ok=False)
    rng=np.random.default_rng(args.seed)
    counts={}
    for base,path in sources.items():
        y,sr=librosa.load(path,sr=SAMPLE_RATE,mono=True)
        if not y.size or not np.isfinite(y).all():
            raise ValueError(f'Invalid audio: {path.name}')
        variants={
            'orig':y,
            'pitchup':librosa.effects.pitch_shift(y,sr=sr,n_steps=PITCH_STEPS),
            'pitchdown':librosa.effects.pitch_shift(y,sr=sr,n_steps=-PITCH_STEPS),
            'noisy_gauss':y+NOISE_FACTOR*rng.standard_normal(len(y)),
            'noisy_uniform':y+NOISE_FACTOR*rng.uniform(-1,1,len(y)),
        }
        if len(y)/sr > MIN_STRETCH_SECONDS:
            try:
                fast=librosa.effects.time_stretch(y,rate=FAST_RATE)
                slow=librosa.effects.time_stretch(y,rate=SLOW_RATE)
            except Exception as exc:
                print(f'Time stretch fallback for {path.name}: {exc}')
                variants['verynoisy']=y+FALLBACK_NOISE*rng.standard_normal(len(y))
            else:
                variants.update(fast=fast,slow=slow)
        else:
            variants['verynoisy']=y+FALLBACK_NOISE*rng.standard_normal(len(y))
        for suffix,signal in variants.items():
            if not len(signal) or not np.isfinite(signal).all():
                raise ValueError(f'Invalid generated signal: {base} {suffix}')
            sf.write(args.output/f'{base}_{suffix}.wav',signal,sr,subtype='PCM_16')
            counts[suffix]=counts.get(suffix,0)+1
    print('Generated counts:',counts,'total:',sum(counts.values()))

if __name__=='__main__':
    main()
