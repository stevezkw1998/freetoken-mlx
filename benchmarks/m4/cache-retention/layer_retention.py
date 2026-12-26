"""Private, decode-only implementation candidate; no model loader/CLI changes."""
from collections import Counter
from typing import Callable, Any

class FixedLayerRetentionCache:
    """Equal-sized, per-layer persistent quota, non-retained misses bypass.

    Exactly one synchronous token-layer group at a time. Caller must ensure
    evaluator and completion callback do not retain references to non-selected
    weights or leave GPU work outstanding. Slot bound counts owned handles only;
    allocator/graph/shard overhead and real resident memory require separate tests.
    """
    def __init__(self, sources, num_experts, total_slots, top_k, materialize:Callable[[Any,int],Any], synchronize:Callable[[Any],None]):
        if type(num_experts) is not int or type(total_slots) is not int or type(top_k) is not int or not sources or not 0<top_k<=num_experts:
            raise ValueError("invalid cache dimensions")
        self.sources=tuple(sources);self.L=len(sources);self.E=num_experts;self.k=top_k;self.total_slots=total_slots
        self.quota=(total_slots-top_k)//self.L
        if self.quota<1 or self.quota>num_experts:
            raise ValueError("need >=1 retained expert per layer plus one transient top-k group")
        self._slots=[{} for _ in sources];self._counts=[Counter() for _ in sources];self._last=[{} for _ in sources];self._time=0
        self._materialize=materialize;self._sync=synchronize; self._busy=False;self._poisoned=False
        self.hits=0;self.misses=0;self.evictions=0;self.peak_owned_handles=0

    def evaluate(self, layer, experts, compute:Callable[[tuple],Any]):
        if self._poisoned: raise RuntimeError("cache poisoned: abort and discard worker")
        if self._busy: raise RuntimeError("overlapping groups forbidden")
        if type(layer) is not int or not 0<=layer<self.L: raise IndexError("layer")
        ids=tuple(experts)
        if len(ids)!=self.k or len(set(ids))!=self.k or any(type(e)is not int or not 0<=e<self.E for e in ids):
            raise ValueError("require one single-token group of distinct top-k expert IDs")
        old=self._slots[layer];hits=sum(e in old for e in ids);misses=self.k-hits
        owned=sum(map(len,self._slots))+misses
        if owned>self.total_slots:raise RuntimeError("slot budget exceeded")
        self._busy=True
        try:
            # Preserve old retained handles until all expert computation completes.
            current={e:(old[e] if e in old else self._materialize(self.sources[layer],e)) for e in ids}
            values=tuple(current[e] for e in ids)
            output=compute(values)
            self._sync(output) # contract: actual buffer references before release may exceed handle count
            self._time+=1;t=self._time
            counts=self._counts[layer];last=self._last[layer]
            for e in ids: counts[e]+=1;last[e]=t
            available={**old,**current}
            keep=sorted(available,key=lambda e:(-last[e],-counts[e],e))[:self.quota]
            self._slots[layer]={e:available[e] for e in keep}
            self.hits+=hits;self.misses+=misses
            self.evictions+=len(set(old)-set(keep))
            self.peak_owned_handles=max(self.peak_owned_handles,owned)
            assert sum(map(len,self._slots))<=self.L*self.quota
            return output
        except BaseException:
            # The end-to-end caller must stop the worker: an exceptional callback
            # may have queued work, so reusing the cache cannot be presumed safe.
            self._poisoned=True
            raise
        finally:self._busy=False

    def stats(self):
        return dict(hits=self.hits,misses=self.misses,loads=self.misses,evictions=self.evictions,retained=sum(map(len,self._slots)),retained_limit=self.L*self.quota,total_slots=self.total_slots,peak_owned_handles=self.peak_owned_handles,poisoned=self._poisoned)

def decode_switch(mx, x, indices, cache, layer, linear, swiglu):
    """Reference operation preserving existing ordered accumulation.
    Deliberately fails closed on prefill/other batch shapes. No grouped GEMV yet.
    """
    if x.ndim!=3 or x.shape[:2]!=(1,1) or tuple(indices.shape)!=(1,1,cache.k):
        raise ValueError("experimental decode only; prefill must use original path")
    ids=[int(v) for v in indices.reshape(-1).tolist()]
    def compute(rows):
        output=None
        for e,(up,gate,down) in zip(ids,rows):
            y=linear(mx,swiglu(linear(mx,x,gate),linear(mx,x,up)),down)
            y=mx.where((indices==e)[...,None],y[...,None,:],0)
            output=y if output is None else output+y
        return output
    return cache.evaluate(layer,ids,compute)
