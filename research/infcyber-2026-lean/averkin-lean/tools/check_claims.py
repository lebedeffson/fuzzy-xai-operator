#!/usr/bin/env python3
"""Check registry references, then ask Lean to resolve declarations and print axiom dependencies."""
import argparse, json, re, shutil, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--static', action='store_true'); args=parser.parse_args()
    claims=json.loads((ROOT/'claims.json').read_text(encoding='utf-8'))['claims']
    ids=[c['id'] for c in claims]; names=[c['lean'] for c in claims]
    assert len(ids)==len(set(ids))==30 and len(names)==len(set(names)), 'duplicate or missing claims'
    assert all(c['status']=='formalized' for c in claims)
    used=set()
    for p in (ROOT/'paper').glob('**/*.tex'):
        t=re.sub(r'(?<!\\)%.*','',p.read_text(encoding='utf-8'))
        used.update(re.findall(r'\\leanref\{([^}\s]+)\}',t))
    assert used==set(ids), (sorted(set(ids)-used),sorted(used-set(ids)))
    source='\n'.join(p.read_text(encoding='utf-8') for p in (ROOT/'Papers'/'Explain').glob('*.lean'))
    for name in names:
        assert re.search(r'\b(?:theorem|lemma)\s+'+re.escape(name.split('.')[-1])+r'\b',source), name
    print('OK: 30 registry entries match source theorem names and mathematical supplement references (static; not kernel verification).')
    if args.static:return
    if not shutil.which('lake'):raise SystemExit('Lean toolchain is missing: kernel check NOT RUN')
    outdir=ROOT/'.verify';outdir.mkdir(exist_ok=True)
    path=outdir/'CheckClaims.lean'
    path.write_text('import Papers\n'+'\n'.join(f'#check {n}\n#print axioms {n}' for n in names)+'\n',encoding='utf-8')
    p=subprocess.run(['lake','env','lean',str(path)],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    output=p.stdout+p.stderr
    (outdir/'lean-claims.log').write_text(output,encoding='utf-8');print(output)
    if p.returncode:raise SystemExit(p.returncode)
    permitted={'propext','Classical.choice','Quot.sound'}
    seen=set()
    for line in output.splitlines():
        m=re.search(r"'([^']+)' (?:depends on axioms: \[(.*?)\]|does not depend on any axioms)",line)
        if m:
            seen.add(m.group(1));deps={v.strip() for v in (m.group(2) or '').split(',') if v.strip()}
            assert deps<=permitted, (m.group(1),deps-permitted)
    assert set(names)<=seen, ('missing axiom reports',set(names)-seen)
    print('PASS: Lean resolved 30 declarations; only standard permitted axioms. This does not certify the empirical results.')
if __name__=='__main__':main()
