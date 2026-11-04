"""Create a portable results ZIP, excluding raw data and checkpoints."""
import argparse
import json
import time
import zipfile
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--root',required=True)
p.add_argument('--output',required=True)
a=p.parse_args()
root=Path(a.root).resolve(); output=Path(a.output).resolve()
output.parent.mkdir(parents=True,exist_ok=True)
files=[p for p in root.rglob('*') if p.is_file() and p.suffix in {'.json','.jsonl','.csv','.parquet','.png','.pdf'}]
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
    for path in files: z.write(path,path.relative_to(root))
    z.writestr('bundle-manifest.json',json.dumps({'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'file_count':len(files),'excludes':['checkpoints','raw weather data']},indent=2))
print(output)
