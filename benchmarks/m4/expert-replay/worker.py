"""Private harness for real, frozen layer-zero tensors. No inference server."""
import argparse, os, sys, json, gc, time, resource
from pathlib import Path
from tools_local import *
import numpy as np
clock=time.perf_counter_ns
ENTRY=2048*1408*2*3
def emit(**r): print(json.dumps(r,separators=(',',':'),allow_nan=False),flush=True)
def oracle(out):
    index,off=location_table()
    p=page_fraction(index,off,range(60))
    hashes={}
    before=monitor.physical()
    with open(next(iter(index.values())),'rb') as f:
        for i,(name,(a,n)) in enumerate(sorted(off.items(),key=lambda t:t[1][0])):
            b=os.pread(f.fileno(),n,a)
            check(len(b)==n,'truncated projection')
            hashes[name]=sha(b)
            del b
            if i%12==0:time.sleep(.02)
    after=monitor.physical()
    save(out/'hashes.json',dict(projections=hashes,bytes=sum(n for a,n in off.values()),
         digest=sha(json.dumps(hashes,sort_keys=True,separators=(',',':')).encode())))
    emit(kind='oracle',before=p,after=page_fraction(index,off,range(60)),n=len(hashes),
         physical_before=before,physical_after=after)
def measure(arm):
    r=arm.stats()
    for k in ('hits','misses','bytes_read','experts_read','requests','read_wait_ns'):
        if isinstance(r.get(k),list):r[k]=sum(r[k])
    return r
def init():
    import mlx.core as mx
    check(mx.metal.is_available(),'Metal unavailable')
    mx.set_memory_limit(768*MIB)
    mx.set_cache_limit(32*MIB)
    mx.reset_peak_memory()
    return mx
def counters(mx):
    p=monitor.physical()
    check(p is not None,'missing libproc')
    return dict(**p,rss_max_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                mlx_peak_bytes=mx.get_peak_memory(),mlx_active_bytes=mx.get_active_memory(),
                mlx_cache_bytes=mx.get_cache_memory())
def loadarm(name):
    if name=='metal':from official_arm import Arm
    elif name=='mlx':from mlx_arm import Arm
    elif name=='grouped':from grouped_arm import Arm
    else:raise ValueError('arm')
    return Arm
def pilot(a):
    mx=init()
    index,offsets=location_table()
    Arm=loadarm(a.arm)
    oracle=json.loads((ROOT/'evidence/hashes.json').read_bytes())['projections']
    arm=Arm(MODEL,index,a.slots)
    try:
        emit(kind='start',stats=measure(arm),memory=counters(mx))
        total=0
        for i in range(15):
            ids=list(range(i*4,i*4+4))
            handles=arm.ensure(ids,i+1)
            for expert,h in zip(ids,handles,strict=True):
                for r,w in zip(ROLES,arm.projections(h),strict=True):
                    check(w.dtype==mx.bfloat16,'dtype')
                    bits=np.asarray(w.view(mx.uint16)).tobytes()
                    check(sha(bits)==oracle[key(expert,r)],'byte mismatch '+key(expert,r))
                    total+=1
                del w,bits,h
            if i in (0,7,14):
                x=(mx.arange(2048,dtype=mx.float32).reshape(1,-1)/4096-.25).astype(mx.bfloat16)
                expert=mx.array([ids],dtype=mx.int32)
                weights=mx.array([[.02,.03,.04,.05]],dtype=mx.bfloat16)
                y=arm.forward(x,expert,weights,handles);mx.eval(y)
                check(y.shape==(1,2048) and y.dtype==mx.bfloat16,'output shape or dtype')
                out=np.asarray(y.astype(mx.float32));check(np.isfinite(out).all(),'nonfinite')
                np.save(a.out/f'probe-{i}.npy',out,allow_pickle=False)
                emit(kind='probe',step=i+1,norm=float(np.linalg.norm(out)),stats=measure(arm))
                del x,y,out
            del handles
        emit(kind='done',verified=total,stats=measure(arm),memory=counters(mx))
    finally:arm.close()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('job');p.add_argument('--arm');p.add_argument('--slots',type=int,choices=(8,24),default=8);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.job=='oracle':oracle(a.out)
    elif a.job=='pilot':pilot(a)
    else:
        from replay import run
        run(a)
if __name__=='__main__':main()
