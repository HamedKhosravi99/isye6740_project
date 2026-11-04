"""Run existing shared baselines and paired transformer comparisons; no training."""
import argparse
import json
import shutil
from pathlib import Path
import pandas as pd
from src.data import load
from src.baselines import persistence, climatology
from src.score import save_predictions, score, compare, holm


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--horizon',type=int,choices=[1,3,6,12,24],default=6)
    p.add_argument('--split',choices=['val','test_common'],default='val')
    p.add_argument('--final-test',action='store_true')
    p.add_argument('--transformer-root',help='Drive folder containing transformer run directories')
    a=p.parse_args()
    if a.split=='test_common' and not a.final_test:
        p.error('Test evaluation requires --final-test after all choices are frozen.')
    output=Path(a.output)/f'baselines_H{a.horizon}_{a.split}'
    output.mkdir(parents=True,exist_ok=True)
    d=load(a.split,a.horizon)
    rows=[]; paths={}
    for name,fn in [('persistence',persistence),('climatology',climatology)]:
        prob,mean=fn(d)
        original=save_predictions(d,prob,mean,family='baseline',variant=name)
        path=output/original.name
        shutil.copy2(original,path); paths[name]=path
        result=score(path)
        result.summary.to_csv(output/f'{name}-scores.csv')
        result.per_county.to_csv(output/f'{name}-per-county.csv',index=False)
        rows.append(dict(model=name,**result.summary['value'].to_dict()))
    if a.transformer_root:
        # Group matching seed files; do not silently choose between tuned configs.
        grouped={}
        for path in Path(a.transformer_root).rglob(f'transformer_*__H{a.horizon}__{a.split}__s*.parquet'):
            specpath=path.parent/'experiment.json'
            if not specpath.exists(): continue
            spec=json.loads(specpath.read_text())
            if spec['fold'] is not None: continue
            grouped.setdefault(spec['variant'],[]).append((spec,path))
        for variant,runs in sorted(grouped.items()):
            seeds=[s['seed'] for s,_ in runs]
            configs={json.dumps(s['config'],sort_keys=True) for s,_ in runs}
            if len(set(seeds))!=len(seeds) or len(configs)!=1:
                raise ValueError(f'{variant}: duplicate seeds or multiple configs; provide a clean selected-run root')
            files=[path for _,path in sorted(runs,key=lambda x:x[0]['seed'])]
            paths[variant]=files
            result=score(files)
            result.summary.to_csv(output/f'{variant}-scores.csv')
            rows.append(dict(model=variant,**result.summary['value'].to_dict()))
    pd.DataFrame(rows).to_csv(output/'summary.csv',index=False)
    contrasts=[]
    # Declared screening contrasts; p-values remain validation diagnostics.
    for left,right in [('wca','own'),('wca','spatial'),('wca','isotropic'),('wca','upwind'),('wca','persistence'),('wca','climatology')]:
        if left in paths and right in paths:
            c=compare(paths[left],paths[right]).reset_index()
            c.insert(0,'contrast',f'{left}-minus-{right}')
            contrasts.append(c)
    if contrasts:
        c=pd.concat(contrasts,ignore_index=True)
        c['p_holm_headline']=float('nan')
        mask=c['metric'].isin(['rmse','auroc','auprc','brier'])
        c.loc[mask,'p_holm_headline']=holm(c.loc[mask,'p'].to_numpy())
        c.to_csv(output/'paired-comparisons.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print('Saved to',output)

if __name__=='__main__': main()
