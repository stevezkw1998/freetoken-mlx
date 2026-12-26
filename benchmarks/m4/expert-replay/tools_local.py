"""Read-only access to the two pinned source trees and macOS counters."""
from pathlib import Path
import hashlib, json, os, struct, sys, ctypes as c, mmap
ROOT=Path(__file__).resolve().parent
FT=Path(os.environ['ORIG']).resolve()
sys.path[:0]=[str(ROOT),str(FT/'python'),str(FT/'benchmarks/m4'),str(FT/'benchmarks/m4/metal')]
import guard, monitor
MODEL=Path(os.environ.get('MODEL',Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen1.5-MoE-A2.7B/snapshots/1a758c50ecb6350748b9ce0a99d2352fd9fc11c9'))
MIB=2**20
ROLES=('up_proj','gate_proj','down_proj')
def key(e,role): return f'model.layers.0.mlp.experts.{e}.{role}.weight'
def sha(b): return hashlib.sha256(b).hexdigest()
def save(p,value):
    with Path(p).open('x') as f: json.dump(value,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def check(ok,msg):
    if not ok: raise ValueError(msg)
def location_table():
    pins=json.loads((ROOT/'evidence/model.json').read_bytes())
    check(sha((MODEL/'config.json').read_bytes())==pins['files_sha256']['config.json'],'config')
    index={}; offsets={}
    for s in pins['shards']:
        file=MODEL/s['file']
        check(file.stat().st_size==s['bytes'] and file.resolve().name==s['hf_blob_id'],'shard identity')
        with file.open('rb') as f:
            n=int.from_bytes(f.read(8),'little')
            check(0<n<16*MIB,'header length')
            for name,item in json.loads(f.read(n)).items():
                if name.startswith('model.layers.0.mlp.experts.'):
                    a,b=item['data_offsets']; shape=item['shape']
                    check(item['dtype']=='BF16' and shape==([2048,1408] if '.down_proj.' in name else [1408,2048])
                          and b-a==2048*1408*2 and 8+n+b<=s['bytes'],'tensor')
                    index[name]=str(file)
                    offsets[name]=(8+n+a,b-a)
    check(set(index)=={key(e,r) for e in range(60) for r in ROLES},'expert keys')
    check(len(set(index.values()))==1,'unexpected shard split')
    return index,offsets
def page_fraction(index,offsets,experts):
    """Sample page residency for the union of the requested layer-0 matrix intervals."""
    libc=c.CDLL(None,use_errno=True)
    libc.mmap.argtypes=[c.c_void_p,c.c_size_t,c.c_int,c.c_int,c.c_int,c.c_longlong]
    libc.mmap.restype=c.c_void_p
    libc.mincore.argtypes=[c.c_void_p,c.c_size_t,c.c_void_p]
    libc.munmap.argtypes=[c.c_void_p,c.c_size_t]
    page=mmap.PAGESIZE
    blocks=set()
    for e in set(experts):
        for role in ROLES:
            a,n=offsets[key(e,role)]
            blocks.update(range(a//page,(a+n+page-1)//page))
    lo,hi=min(blocks),max(blocks)+1
    size=page*(hi-lo)
    vec=(c.c_ubyte*(hi-lo))()
    with open(next(iter(index.values())),'rb') as f:
        ptr=libc.mmap(None,size,mmap.PROT_READ,mmap.MAP_SHARED,f.fileno(),lo*page)
        if ptr in (None,c.c_void_p(-1).value): raise OSError(c.get_errno(),'mmap')
        try:
            if libc.mincore(ptr,size,vec):raise OSError(c.get_errno(),'mincore')
            count=sum(vec[b-lo]&1 for b in blocks)
        finally: libc.munmap(ptr,size)
    return dict(page_bytes=page,resident=count,total=len(blocks),fraction=count/len(blocks))
