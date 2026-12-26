"""Timing windows for one layer at two slot budgets. See PROTOCOL.md before use."""
import gc, os, json, sys, time
from pathlib import Path
import numpy as np
from tools_local import *
from worker import init, counters, emit, loadarm, measure, clock, ENTRY
def traces():
    doc=json.loads((ROOT/'evidence/routes.json').read_bytes())
    check(doc['provenance']['tokenizer_sha256']==json.loads((ROOT/'evidence/model.json').read_bytes())['files_sha256']['tokenizer.json'],'tokenizer')
    tr=doc['traces']; rows={}
    for name,n in [('en8',8),('en32',32),('zh32',32),('code32',32),
                   ('sequential',16),('repeated',16),('shifted',16),('serial_en32',32)]:
        base=tr['zh' if name=='zh32' else 'code' if name=='code32' else 'en']
        ids=base['ids'][:n]
        if name=='sequential':ids=[[(4*t+j)%60 for j in range(4)] for t in range(n)]
        if name=='repeated':ids=[[0,1,2,3] for _ in range(n)]
        if name=='shifted':ids=[[4*(t%2)+8*(t//8)+j for j in range(4)] for t in range(n)]
        check(all(len(set(x))==4 and min(x)>=0 and max(x)<60 for x in ids),'routes')
        x=(np.array(base['input_bits'][:n],dtype=np.uint32)<<16).view(np.float32)
        weights=np.array(base['weights'][:n],dtype=np.float32)
        check(x.shape==(n,2048) and weights.shape==(n,4) and np.isfinite(x).all() and np.isfinite(weights).all(),'shape')
        rows[name]=(x,ids,weights)
    return rows
def reference(folder,index,offsets):
    """Untimed FP32 oracle, CPU NumPy BLAS. Group inputs by expert, no cache code."""
    data={k:v for k,v in traces().items() if not k.startswith('serial')}
    result={k:np.zeros((len(ids),2048),dtype=np.float32) for k,(_,ids,_) in data.items()}
    manifest=json.loads((ROOT/'evidence/hashes.json').read_bytes())['projections']
    with open(next(iter(index.values())),'rb') as f:
        for e in range(60):
            hits=[(name,t,j) for name,(_,ids,_) in data.items() for t,g in enumerate(ids) for j,m in enumerate(g) if m==e]
            if not hits:continue
            def read(role):
                k=key(e,role);a,n=offsets[k]
                b=os.pread(f.fileno(),n,a)
                check(sha(b)==manifest[k],'changed projection')
                return (np.frombuffer(b,dtype='<u2').astype(np.uint32)<<16).view(np.float32).reshape((2048,1408) if role=='down_proj' else (1408,2048))
            x=np.stack([data[name][0][t] for name,t,j in hits])
            gate=x@read('gate_proj').T
            middle=(gate/(1+np.exp(-gate)))*(x@read('up_proj').T)
            routed=middle@read('down_proj').T
            for value,(name,t,j) in zip(routed,hits):
                result[name][t]+=value*data[name][2][t,j]
    for a in result.values():check(np.isfinite(a).all(),'reference finite')
    np.savez(folder/'reference.npz',**result)
    emit(kind='reference',shapes={k:list(a.shape) for k,a in result.items()},memory=monitor.physical())
def numeric(y,ref):
    check(y.shape==ref.shape and y.dtype==np.float32 and np.isfinite(y).all(),'invalid output')
    d=np.abs(y.astype(np.float64)-ref.astype(np.float64))
    rel=np.linalg.norm(d,axis=1)/np.maximum(1e-30,np.linalg.norm(ref.astype(np.float64),axis=1))
    return dict(max_abs=float(d.max()),mae=float(d.mean()),relative_l2=float(np.linalg.norm(d)/np.linalg.norm(ref)),
                max_row_relative_l2=float(rel.max()),different=int(np.count_nonzero(d)),elements=int(d.size))
def one_case(arm_name,Arm,mx,index,offsets,name,d,ref,slots):
    x,route,w=d
    ids=sum(route,[])
    serial=name.startswith('serial')
    pages=page_fraction(index,offsets,ids)
    rows=[]
    for t,g in enumerate(route):
        a=mx.array(x[t:t+1],dtype=mx.bfloat16)
        i=mx.array([g],dtype=mx.int32)
        b=mx.array(w[t:t+1],dtype=mx.bfloat16)
        mx.eval(a,i,b)
        rows.append((a,i,b,g))
    mx.synchronize();mx.reset_peak_memory()
    t=clock();arm=Arm(MODEL,index,slots);mx.synchronize()
    setup=clock()-t
    start=measure(arm)
    check(start['hits']==start['misses']==0 and start['capacity']==slots,'initial occupancy')
    if arm_name=='metal':check(start['physical_bank_bytes']==slots*ENTRY,'bank allocation')
    outputs={};step=0
    try:
        for stage in ('empty','repeat'):
            previous=measure(arm)
            ready=page_fraction(index,offsets,ids)
            preprime=ready
            if ready['fraction']<.995:
                with open(next(iter(index.values())),'rb') as f:
                    for e in sorted(set(ids)):
                        for role in ROLES:
                            off,n=offsets[key(e,role)]
                            check(len(os.pread(f.fileno(),n,off))==n,'prime')
                ready=page_fraction(index,offsets,ids)
            check(ready['fraction']>=.98,'page residency after prime')
            before=counters(mx);records=[];results=[]
            for a,i,b,g in rows:
                if serial:
                    costs=[]
                    for e in g:
                        step+=1;req=[e]
                        t=clock();h=arm.ensure(req,step);end=clock()
                        del h
                        costs.append(end-t)
                    records.append({'single_ensure_ns':costs})
                else:
                    step+=1
                    t=clock();handles=arm.ensure(g,step);m=clock()
                    y=arm.forward(a,i,b,handles);mx.eval(y);end=clock()
                    records.append(dict(ensure_ns=m-t,forward_ns=end-m))
                    results.append(y)
                    del handles,y
            mx.synchronize()
            after=counters(mx);final=measure(arm)
            delta={k:final[k]-previous[k] for k in ('hits','misses','bytes_read','experts_read','requests',
                      'read_wait_ns','opens','shard_hits','loads','evictions') if k in final}
            check(delta['hits']+delta['misses']==len(ids),'counter totals')
            if arm_name=='metal':check(delta['experts_read']==delta['misses'],'reads')
            if arm_name!='metal':check(final['resident']<=slots and final['resident']*ENTRY<=slots*ENTRY,'capacity')
            diff=None
            if not serial:
                got=np.concatenate([np.asarray(v.astype(mx.float32)) for v in results],axis=0)
                diff=numeric(got,ref[name])
                outputs[name+'_'+stage]=got
            emit(kind='trial',slots=slots,case=name,arm=arm_name,stage=stage,setup_ns=setup if stage=='empty' else None,
                 route_ids=route,records=records,delta=delta,final_stats=final,logical_bytes=delta['misses']*ENTRY,
                 pages_at_setup=pages,pages_preprime=preprime,pages_before=ready,pages_after=page_fraction(index,offsets,ids),before=before,after=after,
                 process_read_bytes=after['diskio_bytesread']-before['diskio_bytesread'],error=diff)
            if diff:check(diff['relative_l2']<=.02 and diff['max_row_relative_l2']<=.03,'failed FP32 gate')
            del results
    finally:
        arm.close()
    return outputs
def run(a):
    index,offsets=location_table()
    if a.job=='check':
        reference(a.out,index,offsets);return
    mx=init()
    manifest=json.loads((ROOT/'evidence/hashes.json').read_bytes())['projections']
    initial=page_fraction(index,offsets,range(60))
    with open(next(iter(index.values())),'rb') as f:
        for k,(a0,n) in sorted(offsets.items(),key=lambda pair:pair[1][0]):
            check(sha(os.pread(f.fileno(),n,a0))==manifest[k],'weight change')
    emit(kind='source',pages=initial,after=page_fraction(index,offsets,range(60)),verified=len(manifest))
    Arm=loadarm(a.arm)
    ref=np.load(ROOT/'evidence/reference.npz',allow_pickle=False)
    data=traces()
    emit(kind='start',arm=a.arm,slots=a.slots,device=str(mx.default_device()),memory=counters(mx))
    # Compile/evaluate one real route on a throwaway cache. No measured cache inherits its entries.
    def warmup():
        a0=Arm(MODEL,index,a.slots)
        try:
            x0,ids0,w0=data['en8']
            first=ids0[0]
            x1=mx.array(x0[:1],dtype=mx.bfloat16)
            i1=mx.array([first],dtype=mx.int32)
            w1=mx.array(w0[:1],dtype=mx.bfloat16)
            h=a0.ensure(first,1)
            y=a0.forward(x1,i1,w1,h);mx.eval(y);mx.synchronize()
            err=numeric(np.asarray(y.astype(mx.float32)),ref['en8'][:1])
            check(err['relative_l2']<=.03,'warmup')
            emit(kind='warmup',error=err,memory=counters(mx))
        finally:a0.close()
    warmup();gc.collect();mx.synchronize()
    check(mx.get_active_memory()<32*MIB,'warmup did not release')
    all_rows={}
    for name,d in data.items():
        all_rows.update(one_case(a.arm,Arm,mx,index,offsets,name,d,ref,a.slots))
        gc.collect();mx.synchronize()
        check(mx.get_active_memory()<32*MIB,'unreleased MLX arrays')
    np.savez(a.out/'outputs.npz',**all_rows)
    emit(kind='done',arm=a.arm,memory=counters(mx),case_count=len(data),
         output_sha256=sha((a.out/'outputs.npz').read_bytes()))
