"""Train/resume on train/val only; explicit --evaluate unlocks frozen test inference."""
import argparse
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from src.data import load
from src.heads import hurdle_loss
from src.score import save_predictions, score
from .model import Transformer, VARIANTS


def atomic_save(value, path):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--horizon', type=int, choices=[1,3,6,12,24], default=6)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--fold', type=int, choices=range(5))
    p.add_argument('--config', default='wca_transformer/configs/default.json')
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    p.add_argument('--evaluate', action='store_true')
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    spec = dict(config=cfg, variant=args.variant, horizon=args.horizon, seed=args.seed, fold=args.fold)
    identity = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:10]
    run = Path(args.output)/f'{args.variant}_H{args.horizon}_s{args.seed}_fold{args.fold}_{identity}'
    run.mkdir(parents=True,exist_ok=True)
    (run/'experiment.json').write_text(json.dumps(spec,indent=2))
    net = Transformer(args.variant,args.horizon/6, **{k:cfg[k] for k in ['width','heads','layers','dropout']}).to(device)
    optimizer = torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    def batches(d, training=False):
        order = np.random.permutation(len(d['x_seq'])) if training else np.arange(len(d['x_seq']))
        for start in range(0,len(order),cfg['batch_size']):
            idx=order[start:start+cfg['batch_size']]
            tensor=lambda a: torch.as_tensor(a,dtype=torch.float32,device=device)
            geometry=kernel=None
            if args.variant in ('wca','isotropic'):
                distance=np.broadcast_to(d['distance_km'][None,:,:,None],(len(idx),159,159,1))
                geometry=tensor(np.concatenate((d['wind_frame'](idx),distance),-1))
            if args.variant=='upwind': kernel=tensor(d['wind_adjacency'](idx))
            out=net(tensor(d['x_seq'][idx]),tensor(d['x_time'][idx]),tensor(d['x_static']),geometry,kernel)
            yield idx,out,tensor(d['y_total'][idx])
    def predict(d):
        net.eval(); probabilities=[]; means=[]
        with torch.no_grad():
            for _,out,_ in batches(d):
                probabilities.append(out['p_occ'].cpu().numpy()); means.append(out['mu_total'].cpu().numpy())
        return np.concatenate(probabilities),np.concatenate(means)
    def export(d, split=None):
        prob,mean=predict(d)
        if args.fold is not None:
            # Spatial fold pieces are assembled before calling the shared completeness validator.
            from src.score import to_frame
            frame=to_frame(d,prob,mean)
            ids=set(d['county_id'][d['fold_counties']['test']])
            frame=frame[frame.county_id.isin(ids)]
            frame.to_parquet(run/'spatial-piece.parquet',index=False)
        else:
            path=save_predictions(d,p_occ=prob,mu_total=mean,family='transformer',variant=args.variant,seed=args.seed,split=split)
            shutil.copy2(path,run/path.name)
            result=score(path)
            result.summary.to_csv(run/f'{d["split"]}-scores.csv')
            result.per_county.to_csv(run/f'{d["split"]}-per-county.csv',index=False)
            (run/f'{d["split"]}-scores.json').write_text(result.summary.reset_index().to_json(orient='records',indent=2))
    if args.evaluate:
        checkpoint=torch.load(run/'best.pt',map_location=device,weights_only=False)
        net.load_state_dict(checkpoint['model'])
        export(load('test_common',args.horizon,fold=args.fold))
        return
    train=load('train',args.horizon,stride=cfg['stride'],fold=args.fold)
    val=load('val',args.horizon,fold=args.fold)
    counties=np.arange(159) if args.fold is None else train['fold_counties']['train']
    selected=torch.as_tensor(counties,device=device)
    epoch0=0; best=float('inf'); stale=0
    if (run/'last.pt').exists():
        ck=torch.load(run/'last.pt',map_location=device,weights_only=False)
        net.load_state_dict(ck['model']); optimizer.load_state_dict(ck['optimizer'])
        epoch0=ck['epoch']+1; best=ck['best']; stale=ck['stale']
        random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng']); torch.set_rng_state(ck['torch_rng'].cpu())
        if device=='cuda' and ck['cuda_rng'] is not None: torch.cuda.set_rng_state_all(ck['cuda_rng'])
    (run/'hardware.json').write_text(json.dumps({'device':device,'torch':torch.__version__,'gpu':torch.cuda.get_device_name() if device=='cuda' else None,'parameters':sum(a.numel() for a in net.parameters())},indent=2))
    for epoch in range(epoch0,cfg['epochs']):
        if stale>=cfg['patience']: break
        started=time.time(); net.train(); loss_sum=0.; count=0
        for idx,out,y in batches(train,True):
            sliced={k:v.index_select(1,selected) for k,v in out.items()}
            loss=hurdle_loss(sliced,y.index_select(1,selected),args.horizon/6,cfg['amount_weight'])
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.0); optimizer.step()
            loss_sum+=loss.item()*len(idx); count+=len(idx)
        prob,mean=predict(val)
        rmse=float(np.sqrt(((mean[:,counties]-val['y_total'][:,counties])**2).mean(0)).mean())
        improved=rmse<best
        if improved: best=rmse; stale=0
        else: stale+=1
        ck=dict(model=net.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,best=best,stale=stale,
                python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None)
        if improved: atomic_save(ck,run/'best.pt')
        atomic_save(ck,run/'last.pt')
        record=dict(epoch=epoch,train_loss=loss_sum/count,val_county_rmse=rmse,seconds=time.time()-started)
        with (run/'metrics.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
    net.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=False)['model'])
    if args.fold is None: export(val)
    (run/'complete.json').write_text(json.dumps({'best_val_county_rmse':best}))

if __name__=='__main__': main()
