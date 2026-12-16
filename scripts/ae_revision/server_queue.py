"""Run independent server93 diagnostics with read-only input manifests and per-job logs."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO = Path(__file__).resolve().parents[2]
BASE = REPO.parent
DATA = BASE / 'verified'
ARCH = BASE / 'archive'
OUT = BASE / 'out'
FROZEN = DATA / 'archive'
LOG = BASE / 'logs'
MANIFEST = {'data': '881382c474e02aec7f50e309d83bb7775e4afc580038bf5f1b78f46daed80a0c',
            'archive': '7abacac6d4201b69efc335f3b55c341d11a240c80d0079fa5bfb91ea643bbb25'}
MODELS = ('dlinear','patchtst','full')
os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def validate(kind):
    manifest = (REPO/'data' if kind == 'data' else ARCH)/'manifest_sha256.json'
    if digest(manifest) != MANIFEST[kind]:
        raise ValueError(f'Manifest mismatch {kind}')
    files = json.loads(manifest.read_text())['files']
    expected = {}
    for name, spec in files.items():
        loc = DATA/kind/name
        if kind=='archive' and not name.startswith('predictions_2023_2024/'):
            if not name.startswith(('evaluation/', 'frozen_configs/')):
                continue
            loc = ARCH/name
        expected[loc] = spec['sha256']
    for i in range(180):
        missing = [p.name for p in expected if not p.is_file()]
        if not missing: break
        if i % 6 == 0: print('Waiting for',missing,flush=True)
        time.sleep(15)
    else:
        raise FileNotFoundError(missing)
    for path,sha in expected.items():
        if digest(path) != sha:
            raise ValueError(f'Hash mismatch {path}')
    print('Verified',len(expected),kind,'files',flush=True)
    if kind=='archive':
        for f in ['manifest_sha256.json','evaluation','frozen_configs']:
            if not (FROZEN/f).exists(): (FROZEN/f).symlink_to(ARCH/f)


def job(name,script,argv):
    # joblib workers need an importable module for the nested LEAR fits.
    entry = (['-c','from scripts.ae_revision.lear2021 import main; main()']
             if script == 'lear2021' else ['-m','scripts.ae_revision.'+script])
    cmd = [sys.executable,'-u',*entry,*map(str,argv),'--out',str(OUT/name)]
    with (LOG/name).open('a') as log:
        print('start',time.ctime(),cmd,file=log,flush=True)
        proc = subprocess.run(cmd,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
        print('exit',proc.returncode,time.ctime(),file=log,flush=True)
        print(name,proc.returncode,flush=True)
        return proc.returncode


def batch(group):
    validate('archive' if group=='frozen' else 'data')
    with ThreadPoolExecutor(max_workers=4) as pool:
        if group=='frozen':
            a = ['--archive',FROZEN]
            tasks = [('pairs','audit_pairs',a+['--repo',REPO]),('storage','storage',a),
                     ('calibration','calibration',a+['--workers',6])]
        elif group in ('trees','trees_other'):
            regions = ['NSW1'] if group=='trees' else ['QLD1', 'TAS1']
            tasks = [(group,'tree',['--mode','both','--regions',*regions,'--data-root',DATA/'data',
                      '--frozen-root',ARCH/'frozen_configs','--fold','2022H2','--blocks',0,
                      '--threads',16,'--workers',1,'--repeats',100])]
        elif group=='lear':
            tasks = [('lear','lear2021',['--repo',DATA,'--workers',3,'--block-workers',4])]
        else:
            a = ['--repo',DATA,'--archive',ARCH,'--split-cache',OUT/'split_cache','--seeds',2026]
            tasks = [('timexer','neural',a+['--models','timexer','--folds',2021,'--arms','global','--device','cuda:3'])]
            tasks += [(m,'neural',a+['--models',m,'--folds',2021,'2022H2','--arms','global','plain',
                                     'anchor','compress','both','revin','--device',f'cuda:{gpu}'])
                      for m,gpu in zip(MODELS,[1,0,2])]
        futures = [pool.submit(job,*t) for t in tasks]
        return int(any([f.result() for f in futures]))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('group',choices=('frozen','trees','trees_other','lear','neural'))
    args=parser.parse_args()
    print('research/ae-v2-server93-20261216', 'base c0dcf9d877dc5790c745ddf18cd75121a8c1484d',
          {p.name:digest(p) for p in sorted(Path(__file__).resolve().parent.glob('*.py'))}, flush=True)
    sys.exit(batch(args.group))
