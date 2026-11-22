"""Train and evaluate a compact grapheme MFCC + diagonal GMM-HMM baseline."""

import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.fft import dct, rfft
from scipy.signal import resample_poly
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import normalize_russian, read_manifest

ALPHABET = " абвгдежзийклмнопрстуфхцчшщъыьэюя0123456789"
INDEX = {c: i for i, c in enumerate(ALPHABET)}
STATES, WINDOW, HOP, FFT = 3, 400, 160, 512
SELF, FORWARD = np.log(.73), np.log(.27)


def audio(path):
    x, rate = sf.read(path, dtype="float32")
    if x.ndim == 2: x = x.mean(1)
    return resample_poly(x, 16000, rate).astype(np.float32) if rate != 16000 else x


def filters():
    lo, hi = 2595*np.log10(1+np.array([50, 7800])/700)
    edges = 700*(10**(np.linspace(lo, hi, 42)/2595)-1)
    freq = np.fft.rfftfreq(FFT, 1/16000)
    return np.array([np.maximum(0, np.minimum((freq-a)/(b-a), (c-freq)/(c-b)))
                     for a,b,c in zip(edges, edges[1:], edges[2:])], dtype=np.float32).T


MEL, HAMMING = filters(), np.hamming(WINDOW).astype(np.float32)


def mfcc(x):
    x = np.pad(x, (WINDOW//2, WINDOW//2)); x[1:] -= .97*x[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(x, WINDOW)[::HOP]
    power = np.abs(rfft(frames*HAMMING, n=FFT, axis=1))**2
    cep = dct(np.log(np.maximum(power@MEL, 1e-9)), type=2, norm="ortho", axis=1)[:, :13]
    delta = (cep[np.minimum(np.arange(len(cep))+2, len(cep)-1)]-cep[np.maximum(np.arange(len(cep))-2, 0)])/4
    feat = np.concatenate((cep, delta), 1)
    return (feat-feat.mean(0))/np.maximum(feat.std(0), .1)


def fit(features, labels):
    n, d = len(ALPHABET)*STATES, features.shape[1]
    means=np.empty((n,2,d),np.float32); vars=np.empty_like(means); weights=np.empty((n,2),np.float32)
    fallback=features[:10000]
    for s in range(n):
        f=features[labels==s]
        if len(f)<10: f=fallback
        halves=np.array_split(f[np.argsort(f[:,1])],2)
        means[s]=[h.mean(0) for h in halves]; vars[s]=[np.maximum(h.var(0),.05) for h in halves]; weights[s]=.5
    return means,vars,weights


def emissions(f, model):
    means,vars,weights=model; m=means.reshape(-1,means.shape[-1]); v=vars.reshape(m.shape); p=1/v
    off=np.log(weights.reshape(-1))-.5*(np.log(2*np.pi*v)+m*m*p).sum(1)
    scores=-.5*(f*f)@p.T+f@(m*p).T+off
    return logsumexp(scores.reshape(len(f),len(ALPHABET)*STATES,2),axis=2)


def recognize(x, model, entry, following):
    size=len(ALPHABET); ac=emissions(mfcc(x),model).reshape(-1,size,STATES)
    costs=np.full((size,STATES),-np.inf,np.float32); costs[:,0]=ac[0,:,0]+entry
    ids=np.arange(size*STATES).reshape(size,STATES); chars=np.arange(size)
    parents=np.empty(ac.shape,np.int16); jumps=np.zeros((len(ac),size),bool)
    for t in range(1,len(ac)):
        stay=costs+SELF; trans=costs[:,-1,None]+1.5*following+FORWARD-2
        best=trans.argmax(0); start=trans[best,chars]
        cand=stay.copy(); parents[t]=ids
        advance=costs[:,:-1]+FORWARD; cand[:,1:]=np.maximum(stay[:,1:],advance); parents[t,:,1:]-=advance>stay[:,1:]
        jumps[t]=start>stay[:,0]; parents[t,:,0]=np.where(jumps[t],best*STATES+STATES-1,ids[:,0]); cand[:,0]=np.maximum(stay[:,0],start)
        costs=ac[t]+cand
    state=int(costs[:,-1].argmax())*STATES+STATES-1; out=[]
    for t in range(len(ac)-1,0,-1):
        c,phase=divmod(state,STATES)
        if phase==0 and jumps[t,c]: out.append(ALPHABET[c])
        state=int(parents[t,c,phase])
    out.append(ALPHABET[state//STATES]); return "".join(reversed(out)).strip()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--train',type=Path,required=True); p.add_argument('--test',type=Path,required=True); p.add_argument('--audio-dir',type=Path,required=True); p.add_argument('--runs',type=Path,required=True); p.add_argument('--limit-train',type=int,default=2000); a=p.parse_args()
    train=read_manifest(a.train)[:a.limit_train]; test=read_manifest(a.test); examples=[]; size=len(ALPHABET)
    following=np.ones((size,size),np.float32)*.25; entry=np.ones(size,np.float32)*.25
    for row in train:
        text=normalize_russian(row['sentence']); ids=[INDEX[c] for c in text if c in INDEX]; f=mfcc(audio(a.audio_dir/row['path'])); target=np.array([c*STATES+s for c in ids for s in range(STATES)])
        if len(f)<len(target): continue
        entry[ids[0]]+=1
        for x,y in zip(ids,ids[1:]): following[x,y]+=1
        examples.append((f,target))
    features=np.concatenate([x for x,_ in examples]); labels=np.concatenate([t[np.arange(len(x))*len(t)//len(x)] for x,t in examples]); model=fit(features,labels)
    dest=a.runs/'mfcc-gmm-hmm'; dest.mkdir(parents=True,exist_ok=True); started=time.time(); preds=[]
    for i,row in enumerate(test,1):
        preds.append(recognize(audio(a.audio_dir/row['path']),model,np.log(entry/entry.sum()),np.log(following/following.sum(1,keepdims=True))))
        if i%250==0: print(f'GMM-HMM {i}/{len(test)}',flush=True)
    np.savez_compressed(dest/'model.npz',means=model[0],variances=model[1],weights=model[2],alphabet=ALPHABET)
    with (dest/'predictions.csv').open('w',encoding='utf-8',newline='') as s:
        w=csv.DictWriter(s,fieldnames=('path','reference','prediction')); w.writeheader(); [w.writerow({'path':r['path'],'reference':r['sentence'],'prediction':q}) for r,q in zip(test,preds)]
    rev=hashlib.sha256((dest/'model.npz').read_bytes()).hexdigest(); meta={'role':'baseline','checkpoint':'locally-trained-mfcc-gmm-hmm','revision':rev,'training_utterances':len(examples),'test_utterances':len(test),'runtime_seconds':round(time.time()-started,3)}
    (dest/'run.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8'); print(json.dumps(meta,indent=2))


if __name__=='__main__': main()
