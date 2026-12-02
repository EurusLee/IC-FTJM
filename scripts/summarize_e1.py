"""Summarize latest attempts, retaining failures and nonconvergence in denominators."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);args=p.parse_args()
    root=Path(args.output)
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    groups={};jobs=[]
    for spec in manifest['config']['jobs']:
        for arm in spec['arms']:
            key=(spec['scenario'],arm)
            g=groups.setdefault(key,dict(planned=0,completed=0,converged=0,failed=0,pending=0,parameters={}))
            for r in range(spec.get('start',0),spec.get('start',0)+spec['count']):
                g['planned']+=1
                attempts=sorted((root/spec['scenario']/f'r{r:04d}'/arm).glob('attempt-*'))
                state='pending';fit_status='';path=None
                if attempts:
                    path=attempts[-1];sf=path/'status.json'
                    state=json.loads(sf.read_text(encoding='utf-8')).get('state','interrupted') if sf.exists() else 'interrupted'
                    if state=='completed':
                        result=json.loads((path/'summary.json').read_text(encoding='utf-8'))
                        fit_status=result['status'];g['completed']+=1;g['converged']+=int(fit_status=='converged')
                        for name,values in result['parameters'].items():
                            for idx,error in enumerate(np.asarray(values['error']).ravel()):
                                g['parameters'].setdefault((name,idx),[]).append(float(error))
                    elif state in ('failed','interrupted'):g['failed']+=1
                    else:g['pending']+=1
                else:g['pending']+=1
                jobs.append(dict(scenario=key[0],arm=arm,replicate=r,state=state,fit_status=fit_status,
                    attempt=str(path.relative_to(root)) if path else ''))
    def write_csv(name, rows, fields):
        with (root/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    write_csv('jobs.csv',jobs,['scenario','arm','replicate','state','fit_status','attempt'])
    status=[];metrics=[]
    for (scenario,arm),g in groups.items():
        row=dict(scenario=scenario,arm=arm,**{k:v for k,v in g.items() if k!='parameters'})
        row['converged_over_planned']=g['converged']/g['planned'];status.append(row)
        for (name,idx),errors in g['parameters'].items():
            e=np.array(errors);n=len(e);rmse=float(np.sqrt(np.mean(e*e)))
            metrics.append(dict(scenario=scenario,arm=arm,parameter=name,flat_index=idx,n_valid=n,
                bias=float(e.mean()),empirical_sd=float(e.std(ddof=1)) if n>1 else '',rmse=rmse,
                bias_mcse=float(e.std(ddof=1)/np.sqrt(n)) if n>1 else '',
                rmse_mcse_delta=float(np.std(e*e,ddof=1)/(2*rmse*np.sqrt(n))) if n>1 and rmse>0 else ''))
    write_csv('status_summary.csv',status,['scenario','arm','planned','completed','converged','failed','pending','converged_over_planned'])
    write_csv('parameter_summary.csv',metrics,['scenario','arm','parameter','flat_index','n_valid','bias','empirical_sd','rmse','bias_mcse','rmse_mcse_delta'])
    print('Wrote jobs.csv, status_summary.csv, parameter_summary.csv')
    print('Finite nonconverged estimates are included. Failures have no imputed estimate. No prediction, inference, paired contrasts, or Holm correction is computed here.')

if __name__=='__main__':main()
