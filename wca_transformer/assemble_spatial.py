"""Assemble five disjoint held-out fold files and validate using the shared scorer."""
import argparse
from pathlib import Path
import pandas as pd
from src.score import validate, pred_path
p=argparse.ArgumentParser()
p.add_argument('--pieces',nargs=5,required=True)
p.add_argument('--horizon',type=int,required=True)
p.add_argument('--variant',required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--output',required=True)
a=p.parse_args()
f=pd.concat([pd.read_parquet(x) for x in a.pieces],ignore_index=True)
validate(f,a.horizon,'spatial')
path=Path(a.output)/pred_path('transformer',a.variant,a.horizon,'spatial',a.seed).name
path.parent.mkdir(parents=True,exist_ok=True)
f.to_parquet(path,index=False)
print(path)
