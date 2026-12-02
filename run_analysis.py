"""Exploratory, spatially grouped breeding-outcome benchmark. No network at inference.

Run after obtaining public model weights separately. See README.md.
Feature sets/hyperparameters are fixed before inspecting benchmark results.
"""
import os
for key, value in {'TABPFN_DISABLE_TELEMETRY':'1', 'DO_NOT_TRACK':'1',
                   'HF_HUB_OFFLINE':'1', 'HF_HUB_DISABLE_TELEMETRY':'1',
                   'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}.items():
    os.environ[key] = value
import socket
def deny_network(*args, **kwargs):
    raise RuntimeError('Network disabled in the analysis process: local inference only.')
socket.socket.connect = deny_network
socket.socket.connect_ex = deny_network
socket.create_connection = deny_network

import argparse, json, hashlib, time, warnings, importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (brier_score_loss, log_loss, roc_auc_score,
    accuracy_score, balanced_accuracy_score, mean_absolute_error, mean_squared_error)

SEED = 20261110
BASE = ['year','laying_doy','FVC','LAI','NDVI','NPP']
FEATURES = {
    'environment': BASE,
    'structure': BASE + ['nest_type','habitat'],
    'full': BASE + ['nest_type','habitat','concealment_score'],
    'concealment_only': ['concealment_score'],
}
CATEGORICAL = {'year','nest_type','habitat'}
def prepare(path, out):
    # Start from a curated local CSV; use anonymized spatial group labels.
    df = pd.read_csv(path)
    required = set(FEATURES['full'] + ['record_id', 'spatial_group', 'fledglings'])
    if required - set(df):
        raise ValueError(f"Missing fields: {sorted(required - set(df))}")
    df = df[sorted(required)].copy()
    if df[['record_id', 'spatial_group', 'fledglings']].isna().any().any() or not df.record_id.is_unique:
        raise ValueError("Use unique IDs, assigned groups, and known breeding outcomes.")
    y = pd.to_numeric(df.fledglings, errors='raise')
    if not (y.between(0, 6) & (y % 1 == 0)).all():
        raise ValueError("Use integer fledgling counts from 0 to 6 for this benchmark specification.")
    df['fledglings'] = y
    df['success'] = (y > 0).astype(int)
    if df.spatial_group.nunique() < 2:
        raise ValueError("At least two groups are required.")
    for label, fold in df.groupby('spatial_group'):
        if df.loc[~df.index.isin(fold.index), 'success'].nunique() != 2:
            raise ValueError(f"Training data outside group {label!r} must contain both classes.")
    for col in CATEGORICAL:
        df[col] = df[col].fillna('Missing').astype(str)
    return df

def preprocessor(features, tabpfn=False):
    cat = [c for c in features if c in CATEGORICAL]
    num = [c for c in features if c not in CATEGORICAL]
    numeric = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1) if tabpfn else OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    return ColumnTransformer([('num',numeric,num),('cat',enc,cat)],sparse_threshold=0), list(range(len(num),len(num)+len(cat)))

def predict_one(train, test, features, model, task, clf_path, reg_path):
    target = 'success' if task == 'success' else 'fledglings'
    y = train[target].to_numpy()
    if model == 'baseline':
        return np.full(len(test), float(np.mean(y)))
    prep, cat_indices = preprocessor(features, tabpfn=model=='tabpfn')
    X = prep.fit_transform(train[features])
    Xt = prep.transform(test[features])
    if model == 'regularized':
        est = LogisticRegression(C=1.0,max_iter=3000,solver='lbfgs',random_state=SEED) if task=='success' else Ridge(alpha=1.0)
    elif model == 'forest':
        cls = RandomForestClassifier if task=='success' else RandomForestRegressor
        est = cls(n_estimators=500,min_samples_leaf=3,max_features=1.0,random_state=SEED,n_jobs=4)
    elif model == 'tabpfn':
        import torch
        torch.set_num_threads(4)
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        cls = TabPFNClassifier if task=='success' else TabPFNRegressor
        checkpoint = clf_path if task=='success' else reg_path
        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError('Public model checkpoint must already exist locally.')
        est = cls(n_estimators=4,device='cpu',model_path=str(checkpoint),
                  categorical_features_indices=cat_indices,random_state=SEED,n_jobs=4)
    else:
        raise ValueError(model)
    est.fit(X,y)
    if task == 'success':
        return est.predict_proba(Xt)[:,list(est.classes_).index(1)]
    return est.predict(Xt)

def calculate_metrics(pred, out):
    summary, group_rows = [], []
    for (model,fs), d in pred.groupby(['model','feature_set']):
        s = d[d.success == 1]
        row = dict(model=model, feature_set=fs, n=len(d), n_success=len(s),
            brier=brier_score_loss(d.success,d.p_success),
            log_loss=log_loss(d.success,d.p_success,labels=[0,1]),
            auc=roc_auc_score(d.success,d.p_success),
            accuracy=accuracy_score(d.success,d.p_success>=.5),
            balanced_accuracy=balanced_accuracy_score(d.success,d.p_success>=.5),
            conditional_mae=mean_absolute_error(s.fledglings,s.conditional_mean),
            conditional_rmse=mean_squared_error(s.fledglings,s.conditional_mean)**.5,
            joint_mae=mean_absolute_error(d.fledglings,d.expected_fledglings),
            joint_rmse=mean_squared_error(d.fledglings,d.expected_fledglings)**.5,
            conditional_clipped_n=int(d.conditional_clipped.sum()))
        for group, g in d.groupby('spatial_group'):
            ss=g[g.success==1]
            group_rows.append(dict(model=model,feature_set=fs,spatial_group=group,n=len(g),
                brier=brier_score_loss(g.success,g.p_success),
                auc=roc_auc_score(g.success,g.p_success) if g.success.nunique()==2 else np.nan,
                conditional_mae=mean_absolute_error(ss.fledglings,ss.conditional_mean) if len(ss) else np.nan,
                joint_mae=mean_absolute_error(g.fledglings,g.expected_fledglings)))
        gd=pd.DataFrame([g for g in group_rows if g['model']==model and g['feature_set']==fs])
        row['macro_group_brier']=gd.brier.mean()
        row['macro_group_conditional_mae']=gd.conditional_mae.mean()
        summary.append(row)
    pd.DataFrame(summary).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(group_rows).to_csv(out/'metrics_by_group.csv',index=False,encoding='utf-8-sig')
    # Descriptive reliability bins. Sparse bins are not evidence of validated calibration.
    bins=[]
    for (model,fs),d in pred.groupby(['model','feature_set']):
        d=d.copy(); d['bin']=pd.cut(d.p_success,[-.00001,.2,.4,.6,.8,1.00001],include_lowest=True)
        for b,g in d.groupby('bin',observed=True):
            bins.append(dict(model=model,feature_set=fs,bin=str(b),n=len(g),predicted=g.p_success.mean(),observed=g.success.mean()))
    pd.DataFrame(bins).to_csv(out/'calibration_bins.csv',index=False)
    return pd.DataFrame(summary)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--models',nargs='+',choices=['baseline','regularized','forest','tabpfn'],default=['baseline','regularized','forest'])
    ap.add_argument('--feature-sets',nargs='+',choices=list(FEATURES),default=list(FEATURES))
    ap.add_argument('--classifier-model',type=Path)
    ap.add_argument('--regressor-model',type=Path)
    args=ap.parse_args()
    if 'tabpfn' in args.models and not all(p and p.is_file() for p in (args.classifier_model, args.regressor_model)):
        ap.error('TabPFN requires both local checkpoint paths.')
    if args.out.exists() and any(args.out.iterdir()):
        ap.error('Choose a new or empty output directory; existing predictions are not reused.')
    args.out.mkdir(parents=True,exist_ok=True)
    df=prepare(args.input,args.out)
    meta={'seed':SEED,'input_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),
        'n':len(df),'n_success':int(df.success.sum()),'n_groups':df.spatial_group.nunique(),
        'features':FEATURES,'hyperparameter_tuning':False,
        'network_disabled':True,'conditional_support':[1,6],
        'support_note':'Fixed to the 1–6 fledgling range of this study; not a universal species limit.',
        'prediction_time':'First nest check, with vegetation indexed by first-egg date; exact prospective availability requires timestamp reconciliation.',
        'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn']}}
    if 'tabpfn' in args.models:
        meta['versions'].update({p:importlib.metadata.version(p) for p in ['torch','tabpfn']})
        meta['checkpoints']={k:{'name':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for k,p in [('classifier',args.classifier_model),('regressor',args.regressor_model)]}
    (args.out/'run_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    all_rows=[]
    for model in args.models:
        fs_names=['environment'] if model=='baseline' else args.feature_sets
        for fs in fs_names:
            cache=args.out/f'oof_{model}_{fs}.csv'
            result=[]
            for group in sorted(df.spatial_group.unique()):
                t=time.time(); train=df[df.spatial_group!=group];test=df[df.spatial_group==group]
                assert not set(train.record_id) & set(test.record_id)
                assert train.success.nunique()==2
                p=predict_one(train,test,FEATURES[fs],model,'success',args.classifier_model,args.regressor_model)
                q=predict_one(train[train.success==1],test,FEATURES[fs],model,'output',args.classifier_model,args.regressor_model)
                q=np.asarray(q,dtype=float); bounded=np.clip(q,1,6)
                assert np.isfinite(p).all() and np.isfinite(q).all()
                p=np.clip(p,1e-7,1-1e-7)
                for i,(_,r) in enumerate(test.iterrows()):
                    result.append(dict(record_id=r.record_id,spatial_group=group,year=r.year,model=model,feature_set=fs,
                        success=r.success,fledglings=r.fledglings,p_success=float(p[i]),
                        conditional_mean=float(bounded[i]),conditional_raw=float(q[i]),
                        conditional_clipped=int(q[i]!=bounded[i]),expected_fledglings=float(p[i]*bounded[i]),
                        train_n=len(train),train_success_n=int(train.success.sum())))
                print(f'{model}/{fs}: {group} n={len(test)} done in {time.time()-t:.1f}s',flush=True)
            output=pd.DataFrame(result)
            assert len(output)==len(df) and output.record_id.is_unique
            output.to_csv(cache,index=False,encoding='utf-8-sig');all_rows.extend(result)
    pred=pd.DataFrame(all_rows)
    pred.to_csv(args.out/'oof_predictions.csv',index=False,encoding='utf-8-sig')
    m=calculate_metrics(pred,args.out)
    print(m[['model','feature_set','brier','auc','conditional_mae','joint_mae']].to_string(index=False),flush=True)

if __name__=='__main__': main()
