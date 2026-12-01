"""Optional export of trusted multiclass sklearn MLPs to a NEW directory.
Not used during benchmarking. Validate both models on cached vectors before saving.
"""
import os
os.environ['KERAS_BACKEND']='torch'
from pathlib import Path
import argparse
import json
import shutil
from dataset_utils import PROJECT_ROOT

ATOL=1e-5
RTOL=1e-5
BATCH=128


def main():
    import keras
    import joblib
    import numpy as np
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    if keras.backend.backend()!='torch': raise RuntimeError('Expected Keras torch backend')
    data=joblib.load(PROJECT_ROOT/'features_layers_cache.pkl')
    models=[]
    for cat,layer in (('singles',8),('pairs',12)):
        clf=joblib.load(PROJECT_ROOT/f'model_mlp_{cat}.pkl')
        scaler=joblib.load(PROJECT_ROOT/f'scaler_{cat}.pkl')
        encoder_path=PROJECT_ROOT/f'le_{cat}.pkl'
        encoder=joblib.load(encoder_path)
        x=np.asarray(data[cat]['X'][layer])
        if not isinstance(clf,MLPClassifier) or clf.out_activation_!='softmax':
            raise ValueError('Only trained multiclass MLPs are supported')
        if not isinstance(scaler,StandardScaler) or not scaler.with_mean or not scaler.with_std:
            raise ValueError('Expected fitted StandardScaler with centering and scaling')
        if x.ndim!=2 or x.shape[1]!=clf.n_features_in_ or not len(x) or not np.isfinite(x).all():
            raise ValueError(f'{cat}: invalid cache')
        if not np.array_equal(clf.classes_,np.arange(len(encoder.classes_))) or not np.array_equal(np.unique(data[cat]['y']),encoder.classes_):
            raise ValueError(f'{cat}: class order mismatch')
        acts={'relu':'relu','tanh':'tanh','logistic':'sigmoid','identity':'linear'}
        layers=[keras.Input(shape=(x.shape[1],))]
        for i,w in enumerate(clf.coefs_):
            layers.append(keras.layers.Dense(w.shape[1],activation='softmax' if i==len(clf.coefs_)-1 else acts[clf.activation]))
        model=keras.Sequential(layers)
        for i,(w,b) in enumerate(zip(clf.coefs_,clf.intercepts_)):
            w,b=w.astype(np.float64),b.astype(np.float64)
            if i==0:
                b=b-(scaler.mean_/scaler.scale_)@w
                w=w/scaler.scale_[:,None]
            model.layers[i].set_weights([w.astype(np.float32),b.astype(np.float32)])
        p=np.concatenate([clf.predict_proba(scaler.transform(x[i:i+BATCH])) for i in range(0,len(x),BATCH)])
        q=np.concatenate([model.predict(x[i:i+BATCH].astype(np.float32),verbose=0) for i in range(0,len(x),BATCH)])
        top1=bool(np.array_equal(p.argmax(1),q.argmax(1)))
        top3=bool(np.array_equal(np.sort(np.argsort(-p,axis=1)[:,:3],axis=1),np.sort(np.argsort(-q,axis=1)[:,:3],axis=1)))
        if not (np.allclose(p,q,atol=ATOL,rtol=RTOL) and top1 and top3):
            raise ValueError(f'{cat}: equivalence failed; nothing exported')
        models.append((cat,model,encoder_path,dict(category=cat,samples=len(x),max_abs_diff=float(np.abs(p-q).max()),top1_agreement=top1,top3_set_agreement=top3,atol=ATOL,rtol=RTOL)))
    args.output.mkdir(parents=True,exist_ok=False)
    for cat,model,encoder_path,report in models:
        model.save(args.output/f'model_mlp_{cat}.keras')
        shutil.copy2(encoder_path,args.output/encoder_path.name)
    (args.output/'equivalence.json').write_text(json.dumps([m[3] for m in models],indent=2),encoding='utf-8')
    print('New export:',args.output)

if __name__=='__main__': main()
