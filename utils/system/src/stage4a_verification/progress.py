"""Compact read-only snapshots for the current authorized verification job."""
import csv
from pathlib import Path
import json
import os
from .common import ROOT,METHODS,read


def main():
    result=dict(load_average=list(os.getloadavg()),policy_updates=0)
    for phase in ['controlled','wall','diagnostic']:
        path=ROOT/phase/'summary.csv'
        if not path.exists():continue
        with path.open(newline='') as stream:rows=list(csv.DictReader(stream))
        result[phase]=dict(done=len(rows),finished=(ROOT/phase/'finished.json').exists())
        profiles=sorted({r['profile'] for r in rows})
        result[phase]['completed_profiles']=[profile for profile in profiles if sum(r['profile']==profile for r in rows)==565]
    for name in ['verification_checks.json','analysis_checks.json','delivery_local_receipt.json']:
        if (ROOT/name).exists():result[name]=read(ROOT/name)
    print(json.dumps(result,separators=(',',':')),flush=True)


if __name__=='__main__':main()
