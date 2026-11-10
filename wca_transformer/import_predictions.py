"""Validate already-computed test predictions before staging through normal Git LFS."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import pandas as pd
from src.score import validate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    manifest=json.loads((root/'wca_transformer/results/test_H6_s0/prediction_manifest.json').read_text())
    checked=[]
    for item in manifest['files']:
        source=args.source/item['name']
        if source.stat().st_size!=item['size_bytes'] or hashlib.sha256(source.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError(f'Checksum or size mismatch: {source.name}')
        frame=pd.read_parquet(source)
        if len(frame)!=item['rows']: raise ValueError(f'Unexpected row count: {source.name}')
        validate(frame,item['horizon'],item['split'])
        destination=root/item['repository_target']
        if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest()!=item['sha256']:
            raise FileExistsError(f'Refusing to replace different predictions: {destination}')
        checked.append((source,destination))
    for source,destination in checked:
        destination.parent.mkdir(parents=True,exist_ok=True)
        if source.resolve()!=destination.resolve(): shutil.copy2(source,destination)
        print(destination.relative_to(root))
    print('Validated and copied. Use normal git add/commit/push with Git LFS installed; this helper does not push.')

if __name__=='__main__': main()
