"""Synthetic engineering pilot, NOT a real-world surveillance model or agent trial."""
import argparse, csv, hashlib, json, platform
from pathlib import Path
import numpy as np
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
SEED=1729
N=260
DELAY=8
DEV_END=208
TEST_START=216
MODELS=('seasonal_mean','calendar_poisson','signal_poisson')

def synthetic(seed=SEED):
    rng=np.random.default_rng(seed); t=np.arange(N)
    latent=rng.normal(0,1,N); proxy=latent+rng.normal(0,.6,N)
    rate=np.exp(2.7+.24*np.sin(2*np.pi*t/52)+.25*latent)
    return {'t':t,'y':rng.poisson(rate),'proxy':proxy,'available':t+DELAY}

def features(d, ids, signal=False):
    t=d['t'][ids]; cols=[np.sin(2*np.pi*t/52),np.cos(2*np.pi*t/52)]
    if signal: cols.append(d['proxy'][ids])
    return np.column_stack(cols)

def predict(d, train, target, name):
    assert len(train)>0 and np.max(d['available'][train])<=np.min(d['t'][target]), 'unavailable outcomes'
    if name=='seasonal_mean':
        t=d['t'][target]; season=d['t'][train]%52; y=d['y'][train]
        return np.array([(y[np.abs((season-i+26)%52-26)<=4].sum()+5*y.mean())/(np.sum(np.abs((season-i+26)%52-26)<=4)+5) for i in t%52])
    m=make_pipeline(StandardScaler(),PoissonRegressor(alpha=.1,max_iter=500))
    sig=name=='signal_poisson';m.fit(features(d,train,sig),d['y'][train]);return np.maximum(m.predict(features(d,target,sig)),1e-6)

def metrics(y,mu):
    lo=poisson.ppf(.05,mu);hi=poisson.ppf(.95,mu)
    return {'n':len(y),'nll':float(-poisson.logpmf(y,mu).mean()),'mae':float(np.abs(y-mu).mean()),'coverage90':float(np.mean((y>=lo)&(y<=hi))),'mean_width':float(np.mean(hi-lo))}

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run(root=ROOT):
    root=Path(root);out=root/'outputs';fig=root/'figures';out.mkdir(exist_ok=True,parents=True);fig.mkdir(exist_ok=True,parents=True)
    d=synthetic(); records=[]; dev_scores={}; candidates={}
    def log(event,**kw): records.append({'sequence':len(records)+1,'event':event,**kw})
    log('generate_synthetic',seed=SEED,periods=N,delay=DELAY)
    # Development cutoffs: predictions are scored retrospectively using development outcomes only.
    val=np.arange(104,DEV_END)
    for name in MODELS:
        mu=[]
        for i in val:
            train=np.where(d['available']<=i)[0];mu.append(predict(d,train,np.array([i]),name)[0])
        dev_scores[name]=metrics(d['y'][val],np.array(mu));log('development_candidate',model=name,metrics=dev_scores[name])
    selected=min(MODELS,key=lambda n:dev_scores[n]['nll'])
    train=np.where(d['t']<DEV_END)[0]; target=np.arange(TEST_START,N)
    lock={'selected_by_development_nll':selected,'models':list(MODELS),'train_end_exclusive':DEV_END,'test_start':TEST_START,'source_sha256':digest(__file__),'synthetic_only':True}
    (out/'model_lock.json').write_text(json.dumps(lock,indent=2));log('freeze',selected=selected)
    for name in MODELS: candidates[name]=predict(d,train,target,name)
    # Separate scoring function; same process in this pilot, NOT a security boundary.
    y=d['y'][target];test={name:metrics(y,mu) for name,mu in candidates.items()};log('synthetic_evaluation',test=test)
    with (out/'synthetic_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['model','split','n','nll','mae','coverage90','mean_width']);w.writeheader()
        for split,values in [('development',dev_scores),('test',test)]:
            for name,m in values.items():w.writerow({'model':name,'split':split,**m})
    with (out/'synthetic_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['week','synthetic_count',*MODELS]);w.writerows(zip(target,y,*[candidates[n] for n in MODELS]))
    (out/'audit.jsonl').write_text('\n'.join(json.dumps(r) for r in records)+'\n')
    summary={'status':'SYNTHETIC_ENGINEERING_ONLY','seed':SEED,'n_test':len(target),'selected':selected,'development':dev_scores,'test':test,'python':platform.python_version(),'note':'No LLM calls, agent comparison, real patient data, or real-world validation.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#183448','text.color':'#183448','pdf.fonttype':42})
    f,ax=plt.subplots(figsize=(7.5,3.1),layout='constrained');mu=candidates[selected];ax.fill_between(target,poisson.ppf(.05,mu),poisson.ppf(.95,mu),color='#C4E5E1',label='90% nominal interval');ax.plot(target,mu,color='#137D78',lw=1.7,label='Locked candidate');ax.scatter(target,y,s=13,color='#183448',label='Synthetic observations');ax.set(xlabel='Synthetic week',ylabel='Synthetic count',title='Engineering check only | artificial held-out series');ax.legend(fontsize=8,ncol=3,loc='upper center');f.savefig(fig/'synthetic_series.pdf');plt.close(f)
    f,ax=plt.subplots(figsize=(7.5,2.8),layout='constrained');labels=['Seasonal mean','Calendar Poisson','Signal Poisson'];x=np.arange(3);ax.bar(x-.19,[dev_scores[n]['nll'] for n in MODELS],.38,label='Development',color='#96B8C6');ax.bar(x+.19,[test[n]['nll'] for n in MODELS],.38,label='Held-out synthetic',color='#137D78');ax.set_xticks(x,labels);ax.set(ylabel='Mean negative log score',title='Synthetic baseline check | no architecture comparison');ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.0),ncol=2,fontsize=8);ax.set_ylim(0,max([dev_scores[n]['nll'] for n in MODELS]+[test[n]['nll'] for n in MODELS])*1.22);f.savefig(fig/'synthetic_scores.pdf');plt.close(f)
    print(json.dumps(summary,indent=2));return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT);args=parser.parse_args();run(args.root)
