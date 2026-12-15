"""Non-destructive history check, transport package and two-side hash receipts."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import tarfile
from .common import ROOT,CONFIG,read,save,sha

REPORTS=['STAGE4A_CONTROLLED_DELAY_REPORT.md','STAGE4A_CASE_ANALYSIS.md','STAGE4A_CONTROLLED_RUNTIME.md','PI_REVIEW.md','PROJECT_STATUS.json']
ARCHIVE=Path('research/archives/stage4a_verification_start_20261106')


def history():
    old=read(ROOT/'previous_sha256.json');bad=[]
    for original,digest in old.items():
        path=Path(original.replace('\\','/'))
        if str(path).replace('\\','/') in ['research/PI_REVIEW.md','research/PROJECT_STATUS.json']:path=ARCHIVE/path.name
        if not path.is_file() or sha(path)!=digest:bad.append(str(path))
    assert not bad,dict(historical_files_changed=bad)
    return len(old)


def members():
    files=list(Path('src/stage4a_verification').glob('*.py'))
    files+=[CONFIG,Path('configs/STAGE4A_VERIFICATION_TASK.json'),Path('tools/launch_stage4a_verification.py'),Path('tools/stage4a_verification_followthrough.py')]
    files+=[Path('research')/n for n in REPORTS]+list(ARCHIVE.glob('*'))
    files+=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and
        not p.name.startswith('delivery_') and p.suffix not in ['.pyc']]
    return sorted(set(files))


def manifest():
    data={str(p).replace('\\','/'):sha(p) for p in members()}
    save(ROOT/'delivery_members.json',data)
    return data


def verify(side):
    m=read(ROOT/'delivery_members.json');bad=[]
    for name,digest in m.items():
        p=Path(name)
        if not p.is_file() or sha(p)!=digest:bad.append(name)
    assert not bad,bad
    count=history()
    receipt=dict(side=side,passed=True,files=len(m),historical_files_verified=count,
        manifest_sha256=sha(ROOT/'delivery_members.json'),policy_updates=0,
        utc=datetime.now(timezone.utc).isoformat())
    save(ROOT/f'delivery_{side}_receipt.json',receipt)
    return receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['package','verify-local','finalize','manifest'],default='package');a=p.parse_args()
    assert read(ROOT/'analysis_checks.json')['episodes']==1271
    if a.mode=='verify-local':print(verify('local'),flush=True);return
    if a.mode=='manifest':
        manifest();print(verify('remote'),flush=True);return
    if a.mode=='finalize':
        assert read(ROOT/'delivery_local_receipt.json')['passed']
        status=read('research/PROJECT_STATUS.json');status.update(sync='completed',active_evaluation_workers=0,
            active_gpu_learners=0,final_manifest=str(ROOT/'delivery_members.json').replace('\\','/'),
            local_receipt=str(ROOT/'delivery_local_receipt.json').replace('\\','/'),
            remote_receipt=str(ROOT/'delivery_remote_receipt.json').replace('\\','/'))
        save('research/PROJECT_STATUS.json',status)
        manifest();print(verify('remote'),flush=True);return
    assert history()>0
    m=manifest();receipt=verify('remote')
    archive=Path('results/stage4a_verification_sync_20261106.tar.gz')
    assert not archive.exists()
    files=[Path(n) for n in m]+[ROOT/'delivery_members.json',ROOT/'delivery_remote_receipt.json']
    with tarfile.open(archive,'w:gz',compresslevel=3) as stream:
        for path in files:stream.add(path,arcname=str(path).replace('\\','/'))
    save(ROOT/'delivery_transport.json',dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),
        role='Transport snapshot before final two-side receipt; receipts and status are finalized separately.'))
    print(dict(archive=str(archive),bytes=archive.stat().st_size,**receipt),flush=True)


if __name__=='__main__':main()
