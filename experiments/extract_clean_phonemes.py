"""Copy reference recordings to a NEW directory; select only originals.
Use --speaker to select a preferred (local) speaker ID; no personal names in code.
"""
import argparse
import shutil
from pathlib import Path
from dataset_utils import PROJECT_ROOT, scan_dataset

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=PROJECT_ROOT/'dataset_augmented')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--speaker',action='append',default=[])
    args=p.parse_args()
    priority={s.lower():i for i,s in enumerate(args.speaker)}
    originals=[r for r in scan_dataset(args.data_dir) if r[3]=='orig']
    found={}
    for path,speaker,label,_,_ in sorted(originals,key=lambda r:(priority.get(r[1],len(priority)),r[1],r[0].name)):
        found.setdefault(label,path)
    args.output.mkdir(parents=True,exist_ok=False)
    for label,path in found.items(): shutil.copy2(path,args.output/f'{label}.wav')
    print('Copied:',len(found))

if __name__=='__main__': main()
