"""Portable deterministic batch driver. No fitting runs unless 'run' is requested."""
from __future__ import annotations
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
ARMS = ('I-J',)

def write_json(path, value):
    import numpy as np
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()), encoding='utf-8')
    tmp.replace(path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def input_hashes():
    paths = [ROOT/'data/truth.json', ROOT/'data/calibration.json', ROOT/'data/p500_extension.json', Path(__file__).resolve()]
    for folder in ('src/e1sim', 'src/ijm'):
        paths += sorted((ROOT/folder).glob('*.py'))
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def load_config(path, require_rho=True):
    from e1sim.config import SCENARIOS
    cfg = read_json(path)
    if not isinstance(cfg.get('jobs'), list) or not cfg['jobs']:
        raise ValueError('jobs must be a nonempty list')
    if require_rho and cfg.get('rho') is None:
        raise ValueError('rho is not fixed. Set an explicit nonnegative value before running this configuration.')
    if cfg.get('rho') is not None and (not isinstance(cfg['rho'], (int,float)) or cfg['rho'] < 0):
        raise ValueError('rho must be nonnegative')
    if cfg.get('max_iter',0) < 1 or cfg.get('init_iterations',-1) < 0:
        raise ValueError('Invalid iteration limits')
    jobs=[]
    for row in cfg['jobs']:
        if row['scenario'] not in SCENARIOS:
            raise ValueError('Unknown scenario: '+row['scenario'])
        start,count=row.get('start',0),row['count']
        if not isinstance(start,int) or not isinstance(count,int) or start<0 or count<1:
            raise ValueError('start/count must be nonnegative/positive integers')
        for arm in row['arms']:
            if arm not in ARMS:
                raise ValueError('Unimplemented arm: '+arm)
            for r in range(start,start+count):
                jobs.append((row['scenario'],r,arm))
    if len(jobs)!=len(set(jobs)):
        raise ValueError('Duplicate jobs')
    return cfg,jobs

def run_worker(config_path, scenario, replicate, arm, target):
    import numpy as np
    import scipy
    from e1sim.config import resolve
    from e1sim.truth import load_truth
    from e1sim.generator import scenario_truth, generate
    from ijm import FitConfig, fit_joint_model, align_to_truth
    from ijm.estep import e_step
    target=Path(target)
    started=time.perf_counter()
    phase='generation'
    try:
        cfg,_=load_config(config_path)
        s=resolve(scenario)
        truth=load_truth(ROOT/'data/truth.json')
        cal=read_json(ROOT/'data/calibration.json')
        calibration_name=s.get('calibration',scenario)
        st=scenario_truth(s,truth,cal['scenarios'][calibration_name]['h0'])
        ds=generate(st,s['n'],replicate)
        data=ds.data
        counts=np.bincount(data.obs_subject,minlength=data.n)
        checks=dict(n=data.n, measurements=len(data.obs_value), zero_longitudinal=int((counts==0).sum()),
            event_rate=float(np.mean(ds.sub['T']<=1)), finite_R=int(np.isfinite(data.R).sum()),
            intervals_valid=bool(np.all((data.L<ds.sub['T']) & (ds.sub['T']<=data.R))),
            measurements_valid=bool(np.all(data.obs_time<=data.L[data.obs_subject])))
        write_json(target/'data_checks.json',checks)
        if not checks['intervals_valid'] or not checks['measurements_valid']:
            raise ValueError('Data invariants failed')
        np.savez_compressed(target/'data.npz',X=data.X,W=data.W,L=data.L,R=data.R,
            obs_subject=data.obs_subject,obs_feature=data.obs_feature,obs_time=data.obs_time,obs_value=data.obs_value,
            T=ds.sub['T'],U=ds.sub['U'],Z=ds.sub['Z'])
        fitcfg=FitConfig(max_iter=cfg['max_iter'],init_iterations=cfg['init_iterations'],
            order=cfg.get('order',7),survival_block='direct',verbose=True,
            trace_path=str(target/'trace.jsonl'),seed=20261017+replicate)
        write_json(target/'run_config.json',dict(scenario=s,replicate=replicate,arm=arm,rho=cfg['rho'],
            fit=asdict(fitcfg),h0=st.h0,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()))
        phase='fit'
        res=fit_joint_model(data,s['K'],s['tau'],st.basis.interior_knots,
                            rho=cfg['rho'],config=fitcfg,canonical_signs=False)
        write_json(target/'parameters.json',asdict(res.params))
        write_json(target/'history.json',res.history)
        phase='evaluation'
        p=align_to_truth(res.params,dict(A=st.A,C=st.C),res.problem.design.G)
        write_json(target/'aligned_parameters.json',asdict(p))
        des=res.problem.design
        metrics={}
        for name in ('alpha','nu','lam','B','sigma2'):
            est=np.asarray(getattr(p,name)); true=np.asarray(getattr(st,name))
            metrics[name]=dict(truth=true,estimate=est,error=est-true)
        def total_effect(q):
            value=q.alpha[:2]+q.B[1:3]@q.nu
            return np.r_[value,q.B[3]@q.nu,q.alpha[2]] if s['covariates']=='V1' else value
        true,est=total_effect(st),total_effect(p)
        metrics['total_effect']=dict(truth=true,estimate=est,error=est-true)
        labels=['x1','x2']+(['s','b'] if s['covariates']=='V1' else [])
        ceval=e_step(res.problem,res.params,method='quadrature',center='auxiliary',order=cfg.get('eval_order',11))
        baseline=dict(nodes=des.nodes,estimated_cumulative=np.cumsum(p.d))
        if s['association']=='static':
            shift=np.exp(st.alpha@(des.w_center-st.w_ref)+st.nu@st.B.T@(des.x_star-st.x_ref))
            baseline['continuous_reference']=st.h0*shift*des.nodes
        else:
            baseline['note']='M1 is misspecified: no constant-baseline truth comparison after sample centering.'
        summary=dict(scenario=scenario,replicate=replicate,arm=arm,status=res.status,
            iterations=len(res.history)-1,seconds=time.perf_counter()-started,data=checks,parameters=metrics,
            total_effect_labels=labels,objective_start=res.history[0]['objective'],objective_end=res.history[-1]['objective'],
            stationarity=res.history[-1]['stationarity'],warnings=[h['warning'] for h in res.history if 'warning' in h],
            eval_objective=ceval.objective,eval_minus_fit_objective=ceval.objective-res.history[-1]['objective'],
            A_cos=np.sum(p.A*st.A,axis=0),C_cos=np.sum(p.C*(des.G@st.C),axis=0),baseline=baseline)
        write_json(target/'summary.json',summary)
        write_json(target/'status.json',dict(state='completed',fit_status=res.status,seconds=time.perf_counter()-started))
        print('COMPLETED',scenario,replicate,arm,res.status,flush=True)
        return 0
    except Exception:
        (target/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        write_json(target/'status.json',dict(state='failed',phase=phase,seconds=time.perf_counter()-started))
        traceback.print_exc()
        return 1

def batch(args):
    cfg,jobs=load_config(args.config)
    if args.workers<1: raise ValueError('workers must be positive')
    output=Path(args.output).resolve(); output.mkdir(parents=True,exist_ok=True)
    signature=dict(config=cfg,inputs=input_hashes())
    manifest=output/'manifest.json'
    if manifest.exists():
        if not args.resume: raise ValueError('Existing run: use --resume or a new output directory')
        if read_json(manifest)!=signature: raise ValueError('Code/data/config mismatch; use a new output directory')
    else: write_json(manifest,signature)
    lock=output/'.running.lock'
    try: lock.mkdir()
    except FileExistsError: raise ValueError('Run lock exists. Check remote processes before manually clearing a stale lock.')
    active=[]; pending=[]; failed=0
    try:
        for scenario,r,arm in jobs:
            base=output/scenario/f'r{r:04d}'/arm
            attempts=sorted(base.glob('attempt-*')) if base.exists() else []
            if attempts:
                state=read_json(attempts[-1]/'status.json').get('state') if (attempts[-1]/'status.json').exists() else 'interrupted'
                if state=='completed': continue
                if not args.retry_failed:
                    print('SKIP prior failed/interrupted job:',scenario,r,arm,flush=True)
                    failed+=1; continue
            target=base/f'attempt-{len(attempts)+1:03d}'
            pending.append((scenario,r,arm,target))
        print(f'Jobs to run: {len(pending)}; workers: {args.workers}; BLAS threads per worker: 1',flush=True)
        cursor=0
        while cursor<len(pending) or active:
            while cursor<len(pending) and len(active)<args.workers:
                scenario,r,arm,target=pending[cursor];cursor+=1
                target.mkdir(parents=True,exist_ok=False)
                write_json(target/'status.json',dict(state='running'))
                log=(target/'stdout.log').open('w',encoding='utf-8')
                cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'_worker','--config',str(Path(args.config).resolve()),
                     '--scenario',scenario,'--replicate',str(r),'--arm',arm,'--output',str(target)]
                proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                active.append((proc,log,target))
                print('START',target.relative_to(output), 'pid',proc.pid,flush=True)
            for item in active[:]:
                proc,log,target=item
                if proc.poll() is not None:
                    log.close(); active.remove(item)
                    if proc.returncode:
                        failed+=1
                        status=read_json(target/'status.json')
                        if status.get('state')=='running': write_json(target/'status.json',dict(state='failed',exit_code=proc.returncode))
                    print('END',target.relative_to(output),'exit',proc.returncode,flush=True)
            time.sleep(.2)
        return int(failed>0)
    finally:
        for proc,log,target in active:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill();proc.wait()
                write_json(target/'status.json',dict(state='interrupted'))
            log.close()
        lock.rmdir()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('plan','run','_worker'):
        p=sub.add_parser(name);p.add_argument('--config',required=True)
        if name!='plan': p.add_argument('--output',required=True)
        if name=='run':
            p.add_argument('--workers',type=int,default=1);p.add_argument('--resume',action='store_true');p.add_argument('--retry-failed',action='store_true')
        if name=='_worker':
            p.add_argument('--scenario',required=True);p.add_argument('--replicate',type=int,required=True);p.add_argument('--arm',choices=ARMS,required=True)
    args=parser.parse_args()
    if args.command=='plan':
        cfg,jobs=load_config(args.config,require_rho=False)
        print(json.dumps(dict(job_count=len(jobs),rho=cfg.get('rho'),ready_to_run=cfg.get('rho') is not None,jobs=jobs),indent=2));return 0
    if args.command=='run': return batch(args)
    return run_worker(args.config,args.scenario,args.replicate,args.arm,args.output)

if __name__=='__main__': sys.exit(main())
