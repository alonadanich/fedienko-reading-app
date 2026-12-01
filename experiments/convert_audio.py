"""Convert m4a to WAV without overwriting existing files."""
import argparse
from pathlib import Path
import shutil
import subprocess
from dataset_utils import PROJECT_ROOT

SAMPLE_RATE = 16000
CHANNELS = 1

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=PROJECT_ROOT/'raw_audio')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg: raise RuntimeError('Install FFmpeg and add it to PATH')
    files=sorted(args.input.glob('*.m4a'))
    if not files: raise FileNotFoundError('No .m4a files')
    args.output.mkdir(parents=True,exist_ok=False)
    for f in files:
        subprocess.run([ffmpeg,'-nostdin','-n','-loglevel','error','-i',str(f),'-ar',str(SAMPLE_RATE),'-ac',str(CHANNELS),str(args.output/(f.stem+'.wav'))],check=True)
    print('Converted:',len(files))

if __name__=='__main__': main()
