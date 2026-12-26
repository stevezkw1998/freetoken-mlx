"""Guarded, local, one child at a time. No model download or whole model entry."""
from pathlib import Path
import argparse, datetime, json, os, platform, shutil, subprocess, sys, time, fcntl
from tools_local import ROOT, FT, MODEL, MIB, check, save, guard, monitor, sha
def safe(s,strict=False):
    return s['pressure']==1 and s['free_pct'] is not None and s['free_pct']>=(55 if strict else 43) and s['swap_used_mib'] is not None
def stop(s,base,live,sec):
    if not safe(s):return 'pressure_or_missing'
    if s['swap_used_mib']-base>=32:return 'swap_growth'
    if not live:return 'missing_worker_counters'
    if max(live[0],live[1],live[3])>=1536*MIB:return 'worker_memory'
    if sec>=145:return 'deadline'
def execute(label,cmd,folder,env):
    folder.mkdir(parents=True,exist_ok=False)
    samples=[]
    before=[]
    for _ in range(3):
        before.append(guard.snapshot());time.sleep(.27)
    rec=dict(label=label,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),argv=cmd,
             before=before,samples=samples,stop=None)
    if not all(safe(s,True) for s in before) or max(s['swap_used_mib'] for s in before)-min(s['swap_used_mib'] for s in before)>=16:
        rec['stop']='admission'
        save(folder/'record.json',rec);raise SystemExit('admission refused')
    swap=before[-1]['swap_used_mib'];t=time.monotonic()
    with (folder/'stdout').open('xb') as out,(folder/'stderr').open('xb') as err:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=out,stderr=err,start_new_session=True)
        try:
            while p.poll() is None:
                s=guard.snapshot(); live=monitor._proc_rusage(p.pid)
                if p.poll() is not None:break
                elapsed=time.monotonic()-t
                rec['stop']=stop(s,swap,live,elapsed)
                samples.append(dict(**s,t=elapsed,process=live))
                if rec['stop']:break
                time.sleep(.095)
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=2)
                except subprocess.TimeoutExpired:p.kill();p.wait()
    rec.update(exit=p.returncode,seconds=time.monotonic()-t,after=[])
    for _ in range(3):
        time.sleep(.35)
        s=guard.snapshot();rec['after'].append(s)
        if not safe(s) or s['swap_used_mib']-swap>=32: rec['stop']=rec['stop'] or 'post_pressure_or_swap'
    if rec['after'][-1]['free_pct'] is None or rec['after'][-1]['free_pct']<max(55,before[-1]['free_pct']-12):
        rec['stop']=rec['stop'] or 'release_not_confirmed'
    rec['streams']={name:sha((folder/name).read_bytes()) for name in ['stdout','stderr']}
    save(folder/'record.json',rec)
    print(label,p.returncode,rec['stop'],round(rec['seconds'],3),
          'peak_sample_MiB',round(max([s['process'][1] for s in samples if s['process']] or [0])/MIB),
          'post',rec['after'][-1],flush=True)
    if rec['stop'] or p.returncode: raise SystemExit(2)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('job',choices=['routes','oracle','pilot','formal','repeat','check'])
    a.add_argument('--arm',choices=['metal','mlx','grouped'])
    a.add_argument('--label',required=True)
    a.add_argument('--output',type=Path,required=True)
    a.add_argument('--slots',type=int,choices=[8,24],default=8)
    a.add_argument('--block',type=int,choices=[1,2,3,4])
    z=a.parse_args()
    check(platform.system()=='Darwin' and platform.machine()=='arm64','Apple Silicon')
    check(shutil.disk_usage(ROOT).free>10*1024**3,'disk')
    check(subprocess.check_output(['git','-C',str(FT),'rev-parse','HEAD'],text=True).strip()=='0345369929c71efba59c0de81039bf97cbf75137','MLX revision')
    check(z.label.isascii() and z.label.replace('-','').replace('_','').isalnum(),'label')
    env={k:os.environ[k] for k in ['HOME','PATH','TMPDIR','LANG','ORIG','MODEL'] if k in os.environ}
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
               PYTHONNOUSERSITE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    root=z.output.absolute();root.mkdir(parents=True,exist_ok=True)
    with (root/'.serial.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        targets=[(z.label,z.arm)]
        if z.job=='formal':
            check(z.block and not z.arm,'select an ABBA or BAAB block')
            schedule=json.loads((ROOT/'freeze.json').read_bytes())
            for name,digest in schedule['files'].items():
                check(sha((ROOT/name).read_bytes())==digest,name)
            if z.block>2:check(z.slots==8,'grouped scope')
            ep=json.loads((ROOT/'evidence/environment.json').read_bytes())
            for name,digest in ep['local'].items():
                check(sha((FT/name).read_bytes())==digest,name)
            site=Path(sys.executable).parent.parent/'lib/python3.12/site-packages/ftmetal'
            for name,digest in ep['installed'].items():
                check(sha((site/name).read_bytes())==digest,name)
            targets=[(f'{z.label}-{i}-{arm}',arm) for i,arm in enumerate(schedule['orders'][z.block-1])]
        for label,arm in targets:
            folder=root/label
            if z.job=='routes':
                cmd=[sys.executable,'-B','routes.py','--model',str(MODEL),'--out',str(folder/'data')]
            else:
                cmd=[sys.executable,'-B','worker.py',z.job,'--out',str(folder)]
                if arm:cmd+=['--arm',arm]
                cmd+=['--slots',str(z.slots)]
            execute(label,cmd,folder,env)
if __name__=='__main__':main()
