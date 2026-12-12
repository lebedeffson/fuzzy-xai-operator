#!/usr/bin/env python3
"""Re-run every experiment in a temporary directory, compare deterministic results."""
import json, math, os, shutil, subprocess, sys, tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
src=root/'experiments'
def compare(a,b,path=''):
    if isinstance(a,dict):
        if not isinstance(b,dict) or a.keys()!=b.keys():raise AssertionError((path,'keys'))
        for k in a:
            if 'runtime' not in k and not k.endswith('_ms'):compare(a[k],b[k],path+'/'+k)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
    elif isinstance(a,(int,float)) and not isinstance(a,bool):
        assert isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10),(path,a,b)
    else:assert a==b,(path,a,b)
def run_one(p):
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp);env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
        shutil.copy2(p,dest/p.name)
        proc=subprocess.run([sys.executable,str(dest/p.name)],cwd=dest,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
        if proc.returncode:raise RuntimeError(proc.stdout+proc.stderr)
        result='results_'+p.name[4:-3]+'.json'
        compare(json.loads((src/result).read_text()),json.loads((dest/result).read_text()),result)
        print('PASS',p.name,flush=True)
if __name__=='__main__':
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    parser=argparse.ArgumentParser();parser.add_argument('--only',choices=[p.stem[4:] for p in src.glob('run_*.py')]);args=parser.parse_args()
    scripts=sorted(src.glob('run_*.py'));assert len(scripts)==7
    if args.only:scripts=[p for p in scripts if p.stem=='run_'+args.only]
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(run_one,scripts))
    print(f'PASS: {len(scripts)}/{len(scripts)} selected experiments; timing fields excluded.')
