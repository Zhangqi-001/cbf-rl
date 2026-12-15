"""Project-scoped, hashed transfers; existing unequal raw episodes are rejected."""
import argparse,hashlib,json,os,shutil,tarfile
from pathlib import Path
from .common import ROOT,read,save,sha,setup

METHODS=['frozen_sac','plain_sac_matched','intervention_only_sac','recovery_guided_sac',
         'frozen_sac_recoursescorer','qcrac_sac','scorer_no_task','scorer_no_queue']

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def text_identity(path,expected,config_reference=None):
    raw=Path(path).read_bytes();comparison=raw
    if config_reference and config_reference['raw_sha256']!=config_reference['reference_sha256']:
        old=config_reference['raw_sha256'].encode();new=config_reference['reference_sha256'].encode()
        assert comparison.count(old)==1,path
        comparison=comparison.replace(old,new)
    lf=comparison.replace(b'\r\n',b'\n')
    candidates=[comparison,lf,lf.replace(b'\n',b'\r\n')]
    assert expected in [hashlib.sha256(data).hexdigest() for data in candidates],path
    return dict(raw_sha256=hashlib.sha256(raw).hexdigest(),reference_sha256=expected,
        raw_identical=hashlib.sha256(raw).hexdigest()==expected,
        config_reference=config_reference,
        accepted_difference='none' if hashlib.sha256(raw).hexdigest()==expected else
            'CRLF versus LF; frozen manifest config hash reference follows that already verified text identity')

def weights():
    cfg=read('configs/stage4b.json')
    paths=[Path(cfg['stage3c_checkpoint'])]
    paths += [Path('results/stage4a_20261106/training_v3')/m/'final_model.zip'
              for m in ['intervention_only_sac','recovery_guided_sac']]
    paths += [ROOT/'models'/m/'final_model.zip' for m in ['plain_sac_matched','qcrac_sac']]
    paths += [ROOT/'models'/m/'value.pt' for m in ['recourse','recourse_no_queue']]
    return {p.as_posix():file_sha(p) for p in paths}

def inventory(paths):
    return {p.as_posix():dict(bytes=p.stat().st_size,sha256=file_sha(p)) for p in sorted(set(paths))}

def bundle(path,files,manifest_name,metadata):
    manifest=ROOT/manifest_name
    save(manifest,dict(files=inventory(files),**metadata))
    with tarfile.open(path,'x:gz',compresslevel=1,dereference=True) as archive:
        for p in sorted(set(files+[manifest])):archive.add(p,arcname=p.as_posix(),recursive=False)
    result=dict(archive=path.as_posix(),bytes=path.stat().st_size,sha256=file_sha(path),files=len(files))
    save(path.with_suffix(path.suffix+'.json'),result);print(result,flush=True)

def safe_members(archive):
    root=Path.cwd().resolve()
    for info in archive:
        target=(root/info.name).resolve()
        assert target.is_relative_to(root) and not info.issym() and not info.islnk(),info.name
        if info.isdir():continue
        assert info.isfile(),info.name
        yield info,target

def export_evaluation():
    for split,n in [('key',128),('development',1808),('independent',1920)]:
        done=read(ROOT/'evaluation'/split/'completed.json')
        assert done['episodes']==n and set(done['methods'])==set(METHODS)
    paths=[p for p in (ROOT/'evaluation').rglob('*') if p.is_file()]
    assert read(ROOT/'branch_outcomes/completed.json')['episodes']==48
    paths += [p for p in (ROOT/'branch_outcomes').rglob('*') if p.is_file()]
    paths += [p for p in ROOT.glob('local_*.log') if p.is_file()]
    paths += [p for p in ROOT.glob('local_*.json') if p.is_file()]
    paths += [ROOT/'local_crosshost_parity/receipt.json',ROOT/'local_native/build_receipt.json',
              ROOT/'key_candidate_rankings.json',ROOT/'local_native/build_receipt.json']
    paths += list((ROOT/'source_pointwise_development').glob('*'))
    bundle(ROOT/'local_evaluation.tgz',paths,'local_evaluation_manifest.json',
        dict(weights=weights(),config_sha256=sha('configs/stage4b.json'),
             test_freeze_sha256=sha(ROOT/'test_freeze.json'),all_controlled_rows_new=True))

def import_evaluation(path,expected):
    assert file_sha(path)==expected
    manifest_name=(ROOT/'local_evaluation_manifest.json').as_posix()
    with tarfile.open(path,'r:gz') as archive:
        manifest=json.load(archive.extractfile(manifest_name))
        assert manifest['weights']==weights(),'Evaluation/model identity mismatch'
        config_identity=text_identity('configs/stage4b.json',manifest['config_sha256'])
        test_identity=text_identity(ROOT/'test_freeze.json',manifest['test_freeze_sha256'],config_identity)
        for info,target in safe_members(archive):
            if target.exists():
                source=archive.extractfile(info);h=hashlib.sha256()
                for block in iter(lambda:source.read(2**20),b''):h.update(block)
                assert file_sha(target)==h.hexdigest(),f'Unequal existing file preserved: {info.name}'
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(info) as src,target.open('xb') as dst:
                for block in iter(lambda:src.read(2**20),b''):dst.write(block)
        for name,data in manifest['files'].items():
            assert Path(name).stat().st_size==data['bytes'] and file_sha(name)==data['sha256'],name
    save(ROOT/'local_evaluation_import_receipt.json',dict(archive_sha256=expected,files=len(manifest['files']),
        weights_identical=True,config_semantics_identical=True,config_identity=config_identity,
        test_definition_identical=True,test_definition_identity=test_identity,all_file_hashes_verified=True))
    print(dict(imported_files=len(manifest['files']),verified=True),flush=True)


def import_analysis_inputs(path,expected,manifest_name='analysis_input_manifest.json'):
    assert file_sha(path)==expected
    with tarfile.open(path,'r:gz') as archive:
        for info,target in safe_members(archive):
            data=archive.extractfile(info).read()
            if target.exists():
                assert file_sha(target)==hashlib.sha256(data).hexdigest(),info.name
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as stream:stream.write(data)
    manifest=read(ROOT/manifest_name)
    for name,data in manifest['files'].items():
        assert file_sha(name)==data['sha256'] and Path(name).stat().st_size==data['bytes'],name
    print(dict(analysis_input_files=len(manifest['files']),verified=True),flush=True)

def export_core():
    assert read('research/PROJECT_STATUS.json')['status'] in ['analysis_completed_sync_pending','completed']
    paths=[]
    for p in ROOT.rglob('*'):
        if not p.is_file() or 'evaluation' in p.relative_to(ROOT).parts:continue
        if p.suffix in ['.tgz','.gz'] and (p.name.endswith('.tgz') or '.tar.' in p.name):continue
        if '__pycache__' in p.parts or any(part.endswith('.parts') or '.stage4b_parts_' in part for part in p.parts) or p.name.startswith('core_sync'):continue
        paths.append(p)
    for folder in ['src','configs','research/sources_stage4b','results/stage4a_verification_20261106/latency_scripts']:
        paths += [p for p in Path(folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    paths += [Path('research')/n for n in ['METHOD_STAGE4B.md','STAGE4B_EXPERIMENT_REPORT.md',
        'STAGE4B_NOVELTY_ASSESSMENT.md','STAGE4B_RUNTIME_REPORT.md','STAGE4B_QUEUE_DATA_EXTENSION.json',
        'REAL_EXPERIMENT_DATA_INTERFACE.md','PI_REVIEW.md','PROJECT_STATUS.json']]
    paths += [Path('tools/project_python.py'),Path('tools/build_stage4b_windows_native.ps1')]
    paths += list(map(Path,weights()))
    bundle(ROOT/'core_sync.tgz',paths,'core_sync_manifest.json',
        dict(weights=weights(),evaluation_manifest_sha256=sha(ROOT/'local_evaluation_manifest.json'),
             excluded='evaluation files already exist locally and were individually hash-verified on server'))

def import_core(path,expected):
    assert file_sha(path)==expected
    manifest_name=(ROOT/'core_sync_manifest.json').as_posix();mapping={}
    with tarfile.open(path,'r:gz') as archive:
        manifest=json.load(archive.extractfile(manifest_name))
        for info,target in safe_members(archive):
            if os.name=='nt' and info.name.endswith('/_native.so'):
                target=(ROOT/'linux_native'/Path(info.name).parent.name/'_native.so').resolve()
                mapping[info.name]=target.as_posix()
            target.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(info) as src:
                data=src.read()
            if target.exists() and file_sha(target)==hashlib.sha256(data).hexdigest():continue
            # Prior stage files stay intact. Only current project code/current
            # stage reports are synchronized; prior reports were archived first.
            if target.exists():
                backup=ROOT/'local_before_core_sync'/target.relative_to(Path.cwd().resolve())
                backup.parent.mkdir(parents=True,exist_ok=True)
                if not backup.exists():shutil.copy2(target,backup)
                else:assert file_sha(backup)==file_sha(target),'Existing backup differs; preserve before retry'
            target.write_bytes(data)
        for name,data in manifest['files'].items():
            target=Path(mapping.get(name,name))
            assert target.stat().st_size==data['bytes'] and file_sha(target)==data['sha256'],name
        evaluation=read(ROOT/'local_evaluation_manifest.json')
        for name,data in evaluation['files'].items():
            assert Path(name).stat().st_size==data['bytes'] and file_sha(name)==data['sha256'],name
    save(ROOT/'local_sync_receipt.json',dict(archive_sha256=expected,core_files=len(manifest['files']),
        evaluation_files=len(evaluation['files']),all_required_hashes_verified=True,
        linux_native_file_mapping=mapping,windows_native_libraries_preserved=True))
    print(dict(core_files=len(manifest['files']),evaluation_files=len(evaluation['files']),verified=True),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['export-evaluation','import-evaluation','import-analysis','import-figures','export-core','import-core'])
    p.add_argument('--archive',type=Path);p.add_argument('--sha');a=p.parse_args();setup()
    if a.operation=='export-evaluation':export_evaluation()
    elif a.operation=='import-evaluation':import_evaluation(a.archive,a.sha)
    elif a.operation=='import-analysis':import_analysis_inputs(a.archive,a.sha)
    elif a.operation=='import-figures':import_analysis_inputs(a.archive,a.sha,'figure_manifest.json')
    elif a.operation=='export-core':export_core()
    else:import_core(a.archive,a.sha)

if __name__=='__main__':main()
