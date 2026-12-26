"""Recheck archived observed receipts without GPU, model downloads or third-party data."""
import hashlib
import json
import math
import statistics
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def verify():
    summary=json.loads((ROOT/'receipts/metal-summary.json').read_text())
    receipts=json.loads((ROOT/'receipts/metal-workers.json').read_text())
    assert len(receipts)==20
    guard_rows=[]
    with tarfile.open(ROOT/'artifacts/packed-q4-metal-results.tar.gz') as t:
        def read(n): return t.extractfile(n).read()
        def load(n): return json.loads(read(n))
        for l in read('metal-results-manifest.sha256').decode().splitlines():
            h,n=l.split(None,1)
            assert hashlib.sha256(read(n)).hexdigest()==h
        assert load('metal-results/receipts.json')==receipts
        plan=load('metal-results/plan.json')
        assert len(plan)==20 and len(set(map(tuple,plan)))==20
        assert load('metal-results/verified-summary.json')==summary
        for case,arm,mode,i in plan:
            row=next(r for r in receipts if (r['case'],r['arm'],r['mode'],r['pair'])==(case,arm,mode,i))
            n=f'metal-results/{mode}-{case}-{i}-{arm}'
            raw=load(n+'.stdout')
            assert raw=={k:v for k,v in row.items() if k!='pair'}
            assert not read(n+'.stderr')
            g=load(n+'.guard.json')
            assert g[0]['free_bytes']>=1536<<20
            assert row['memory_after']['lifetime_peak_footprint_bytes']<=384<<20
            assert row['mlx_active_bytes']+row['mlx_cache_bytes']<=128<<20
            for x in g:
                assert x['free_bytes']>=768<<20 and x['pressure']==1
                assert x['free_pct']>=75 and x['swapouts']==g[0]['swapouts'] and x['pageouts']==g[0]['pageouts']
                assert abs(x['swap_mib']-g[0]['swap_mib'])<=64
                assert x['physical'] is None or x['physical']['lifetime_peak_footprint_bytes']<=384<<20
            guard_rows.extend(g)
        by=lambda case,arm,mode,pair:next(r for r in receipts if (r['case'],r['arm'],r['mode'],r['pair'])==(case,arm,mode,pair))
        for s in summary['rows']:
            case=s['case']
            a,b=[by(case,arm,'diagnostic',0) for arm in ('global','layer')]
            assert a['full_sha256']==b['full_sha256'] and a['last_sha256']==b['last_sha256']
            assert [a['materializations'],b['materializations']]==s['diagnostic_loads']
            assert [a['shard_opens'],b['shard_opens']]==s['shard_opens']
            savings=[]
            for i in range(4):
                ga,la=[by(case,arm,'timing',i) for arm in ('global','layer')]
                assert ga['last_sha256']==la['last_sha256']==a['last_sha256']
                assert ga['materializations']==a['materializations'] and la['materializations']==b['materializations']
                savings.append(100*(ga['elapsed_ns']-la['elapsed_ns'])/ga['elapsed_ns'])
            assert math.isclose(statistics.median(savings),s['paired_median_saved_pct'])
            assert sum(x>0 for x in savings)==s['wins']
    assert len(guard_rows)==summary['guard_samples']
    assert math.isclose(min(x['free_bytes'] for x in guard_rows)/2**30,summary['min_raw_free_GiB'])
    model=json.loads((ROOT/'receipts/synthetic-prefill-transition.json').read_text())['rows']
    assert len(model)==6
    for a,b in zip(model[::2],model[1::2]):
        assert (a['policy'],b['policy'])==('global','layer')
        for k in ('prompt','targets','dense_hash','prefill_sha256','logits_sha256','top1_ids','routes','kv_offsets'):
            assert a[k]==b[k]
        assert len(a['logits_sha256'])==32 and len(a['routes'])==768
        assert a['stats']['loads']==3072
    g=json.loads((ROOT/'receipts/full-admission-no-go-2026-12-25.json').read_text())
    assert g['status']=='NO-GO' and len(g['rows'])==7 and g['min_raw_free_bytes']<3<<30
    return {'metal_workers':20,'matched_timing_pairs':8,'guard_samples':len(guard_rows),'synthetic_model_logit_steps':96,'synthetic_model_ordered_groups':2304,'full_model_status':'NO-GO; not executed'}

if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
