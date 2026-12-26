"""Offline reanalysis. No engine imports, file mappings or model access."""
from pathlib import Path
import argparse,csv,hashlib,io,json,statistics
import math
ROOT=Path(__file__).resolve().parent
M=1048576
BANK=17301504
REAL=('en32','zh32','code32')
CASES=('en8',*REAL,'sequential','repeated','shifted','serial_en32')
med=statistics.median
def check(v,why):
    if not v:raise ValueError(why)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def expected(name,data):
    n=8 if name=='en8' else 16 if name in ('sequential','repeated','shifted') else 32
    if name=='sequential':return [[(4*t+j)%60 for j in range(4)] for t in range(n)]
    if name=='repeated':return [[0,1,2,3]]*16
    if name=='shifted':return [[(t//8)*8+(t%2)*4+j for j in range(4)] for t in range(n)]
    return data['zh' if name=='zh32' else 'code' if name=='code32' else 'en']['ids'][:n]
def err(a,b):
    import numpy as np
    check(a.shape==b.shape and a.dtype==np.float32 and np.isfinite(a).all(),'array')
    diff=a.astype('float64')-b.astype('float64')
    return (float(np.linalg.norm(diff)/np.linalg.norm(b.astype('float64'))),
            float(max(np.linalg.norm(diff,axis=1)/np.linalg.norm(b,axis=1))),float(np.abs(diff).max()))
def aggregate(rows,case):
    n=sum(r['n'] for r in rows)
    return dict(case=case,n=n,**{k:sum(r[k] for r in rows) for k in ('hits','misses','read_bytes','logical_bytes')},
        **{k:math.fsum(r[k]*r['n'] for r in rows)/n for k in ('ensure_ms','forward_ms','total_ms')})
def analyze(raw):
    freeze=read(ROOT/'freeze.json')
    public = raw.resolve() == (ROOT/'raw').resolve()
    omitted = {'evidence/routes.json','evidence/reference.npz'} if public else set()
    for file,h in freeze['files'].items():
        if file not in omitted:check(sha(ROOT/file)==h,file)
    if public:
        routes = read(ROOT/'evidence/public-routes.json')['traces']
        recorded = read(ROOT/'evidence/recorded-errors.json')
        original = read(raw/'original-sha256.json')
        for target,source in [('routes2/data/routes.json','evidence/routes.json'),
                              ('routes3/data/routes.json','evidence/routes.json'),
                              ('fp32-v2/reference.npz','evidence/reference.npz')]:
            check(original[target]==freeze['files'][source],target)
    else:
        import numpy as np
        routes=read(ROOT/'evidence/routes.json')['traces']
        ref=np.load(ROOT/'evidence/reference.npz',allow_pickle=False)
    entries=[];trials=[];pairs=[];guard=[];errors=[];compare=[];results={};order=[]
    for slots,b in freeze['schedule']:
        for j,arm in enumerate(freeze['orders'][b-1]):
            tag=f's{slots}-b{b}-{j}-{arm}';p=raw/tag
            info=read(p/'record.json')
            check(info['label']==tag and info['exit']==0 and info['stop'] is None and info['utc']>freeze['utc'],tag)
            order.append(info['utc'])
            check(info['argv'][-1]==str(slots) and info['argv'][info['argv'].index('--arm')+1]==arm,'args')
            for name,h in info['streams'].items():check(sha(p/name)==h,tag+' log')
            samples=info['before']+info['samples']+info['after']
            check(len(info['before'])==len(info['after'])==3 and info['samples'],'readings')
            check(all(s['pressure']==1 and s['free_pct']>=43 and s['swap_used_mib']-info['before'][-1]['swap_used_mib']<32 for s in samples),tag+' pressure')
            check(all(max(s['process'][0],s['process'][1],s['process'][3])<1536*M for s in info['samples']),'worker limit')
            guard+=samples
            log=[json.loads(s) for s in (p/'stdout').read_text().splitlines()]
            check([r['kind'] for r in log]==['source','start','warmup']+['trial']*16+['done'],tag+' expected 20 events')
            check(log[0]['verified']==180 and log[2]['error']['relative_l2']<=.03,'inputs')
            outpath=p/'outputs.npz'
            digest=log[-1]['output_sha256']
            if public:
                check(original[tag+'/outputs.npz']==digest,'recorded output digest')
                for stream in ('stdout','stderr'):
                    check(info['streams'][stream]==original[tag+'/'+stream],tag+' original log')
                vals={}
            else:
                check(sha(outpath)==digest,'worker output vector hash')
                with np.load(outpath,allow_pickle=False) as out:
                    vals={k:out[k] for k in out.files}
            work=log[3:-1]
            family='main' if b<=2 else 'kernel'
            design=f'{family}-{slots}'
            proc=log[-1]['memory']
            check(proc['mlx_active_bytes']<32*M,tag+' release')
            entry=dict(id=tag,design=design,arm=arm,slots=slots,block=b,position=j,
                  physical_mib=proc['lifetime_peak_footprint_bytes']/M,rss_mib=proc['rss_max_bytes']/M,
                  sampled_rss_mib=max(s['process'][3] for s in info['samples'])/M,
                  mlx_peak_mib=max(r['after']['mlx_peak_bytes'] for r in work)/M,
                  min_free_pct=min(s['free_pct'] for s in samples),max_pressure=max(s['pressure'] for s in samples),
                  swap_delta_mib=info['after'][-1]['swap_used_mib']-info['before'][-1]['swap_used_mib'],
                  max_swap_growth_mib=max(s['swap_used_mib'] for s in samples)-info['before'][-1]['swap_used_mib'],
                  vector_sha256=digest)
            entries.append(entry)
            rows={}
            for pos,r in enumerate(work):
                name,stage=CASES[pos//2],('empty','repeat')[pos%2]
                check((r['case'],r['stage'],r['arm'],r['slots'])==(name,stage,arm,slots),tag+' order')
                ids=expected(name,routes)
                check(r['route_ids']==ids and len(r['records'])==len(ids),'route IDs or steps')
                check(r['pages_before']['fraction']>=.98 and r['final_stats']['capacity']==slots,'residency')
                d=r['delta'];n=len(ids)
                check(d['hits']+d['misses']==n*4 and r['logical_bytes']==d['misses']*BANK,'counts')
                if arm=='metal':
                    check(d['experts_read']==d['misses'] and r['final_stats']['physical_bank_bytes']==slots*BANK,'native counts')
                else:check(r['final_stats']['resident']<=slots and d['loads']==d['misses'],'MLX counts')
                serial=name=='serial_en32'
                if serial:
                    t=[x for m in r['records'] for x in m['single_ensure_ns']]
                    n*=4;g=[0]*n
                    check(len(t)==128 and r['error'] is None,'serial')
                else:
                    t=[m['ensure_ns'] for m in r['records']];g=[m['forward_ns'] for m in r['records']]
                    if public:
                        v,w,z=recorded['vs_fp32'][arm][name]
                        for key,value in zip(('relative_l2','max_row_relative_l2','max_abs'),(v,w,z)):
                            check(abs(r['error'][key]-value)<1e-7,tag+' recorded error')
                        check(v<=.02 and w<=.03 and z>=0,tag+' recorded gate')
                    else:
                        y=vals[name+'_'+stage]
                        v,w,z=err(y,ref[name])
                        check(v<=.02 and w<=.03 and abs(v-r['error']['relative_l2'])<1e-7,tag+' error')
                        check(np.array_equal(y,vals[name+'_empty']),tag+' divergent repeat')
                    errors.append((v,w,z))
                check(min(t)>0 and (serial or min(g)>0),'monotonic')
                io=r['after']['diskio_bytesread']-r['before']['diskio_bytesread']
                check(io==r['process_read_bytes'] and io>=0,'read counters')
                row=dict(id=tag,design=design,arm=arm,slots=slots,block=b,position=j,case=name,stage=stage,n=n,
                         unit='one_expert' if serial else 'one_position',hits=d['hits'],misses=d['misses'],
                         logical_bytes=r['logical_bytes'],service_bytes=d.get('bytes_read'),read_bytes=io,
                         before_residency=r['pages_before']['fraction'],after_residency=r['pages_after']['fraction'],
                         setup_ms=r['setup_ns']/1e6 if r['setup_ns'] else None,first_ms=(t[0]+g[0])/1e6,
                         ensure_ms=sum(t)/1e6/n,forward_ms=sum(g)/1e6/n,total_ms=(sum(t)+sum(g))/1e6/n)
                trials.append(row);rows[name,stage]=row
            for phase in ['empty','repeat']:
                rows['real96',phase]=aggregate([rows[c,phase] for c in REAL],'real96')
            results[tag]=rows,vals
            if j%2:
                a,c=entries[-2:]
                if a['arm']!='metal':a,c=c,a
                left,lv=results[a['id']];right,rv=results[c['id']]
                for key in lv:
                    compare.append(err(rv[key],lv[key]))
                for key,l in left.items():
                    rr=right[key]
                    check(key[0]!='serial_en32' or l['hits']==rr['hits'],'serial cache mismatch')
                    pairs.append(dict(design=design,case=key[0],stage=key[1],a=a['id'],b=c['id'],
                        order='AB' if a['position']<c['position'] else 'BA',
                        **{f'{side}_{m}':row[m] for side,row in [('a',l),('b',rr)] for m in
                           ('ensure_ms','forward_ms','total_ms','hits','misses','read_bytes','logical_bytes')},
                        b_over_a=rr['total_ms']/l['total_ms']))
            if j%2:results.clear()
    if public:
        compare=list(recorded['mlx_vs_metal'].values())
        check(set(recorded['mlx_vs_metal'])==set(CASES[:-1]),'comparison coverage')
    check(order==sorted(order),'execution order')
    summary=[]
    for design in ['main-8','main-24','kernel-8']:
        for name in ('real96',*CASES):
            for phase in ['empty','repeat']:
                group=[r for r in pairs if (r['design'],r['case'],r['stage'])==(design,name,phase)]
                check(len(group)==4 and sorted(r['order'] for r in group)==['AB','AB','BA','BA'],'balance')
                ratio=[p['b_over_a'] for p in group]
                summary.append(dict(design=design,case=name,stage=phase,
                    **{k:med([p[k] for p in group]) for k in group[0] if k.startswith(('a_','b_'))},
                    ratio_min=min(ratio),ratio_max=max(ratio),b_lower=sum(v<1 for v in ratio)))
    safety=dict(workers=len(entries),phases=len(trials),pairs=len(pairs),readings=len(guard),
                pressure=max(s['pressure'] for s in guard),min_free_pct=min(s['free_pct'] for s in guard),
                max_swap_mib=max(s['swap_used_mib'] for s in guard),min_page_start=min(r['before_residency'] for r in trials),
                min_page_end=min(r['after_residency'] for r in trials),total_measured_read_bytes=sum(r['read_bytes'] for r in trials),
                nonzero_reads=sum(r['read_bytes']>0 for r in trials),
                max_vs_fp32=[max(v[i] for v in errors) for i in range(3)],
                max_cross_arm=[max(v[i] for v in compare) for i in range(3)],
                unique_output_archives={a:len({e['vector_sha256'] for e in entries if e['arm']==a}) for a in ['metal','mlx','grouped']})
    return entries,trials,pairs,summary,safety
def output(raw,target,verify):
    entries,trials,pairs,summary,safety=analyze(raw)
    files={}
    sensitivity=[]
    for e in entries:
        for stage in ('empty','repeat'):
            obs=[r for r in trials if r['id']==e['id'] and r['case'] in REAL and r['stage']==stage]
            pooled=aggregate(obs,'real96')
            first=math.fsum(r['first_ms'] for r in obs)
            sensitivity.append(dict(id=e['id'],design=e['design'],arm=e['arm'],stage=stage,**pooled,
                first_position_ms=first/3,without_first_ms=(pooled['total_ms']*96-first)/93))
    for name,rows in [('real96',sensitivity),('workers',entries),('phases',trials),('pairs',pairs),('summary',summary)]:
        s=io.StringIO(newline='')
        w=csv.DictWriter(s,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
        files[name+'.csv']=s.getvalue().encode()
    files['checks.json']=(json.dumps(safety,indent=2,sort_keys=True)+'\n').encode()
    for name,b in files.items():
        if verify:check((target/name).read_bytes()==b,name)
        else:(target/name).write_bytes(b)
    if raw.resolve()==(ROOT/'raw').resolve():
        print('Public logs verified. Vector digests and error summaries are recorded. No private vectors were evaluated.')
    print(json.dumps(safety))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,default=ROOT/'raw')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args();output(a.raw,a.out,a.verify)
