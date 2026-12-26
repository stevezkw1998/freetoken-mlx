"""One extra arm isolates the existing grouped kernel at fixed eager admission."""
from mlx_arm import MlxArm
from freetoken.mlx_backend import _make_grouped_gemv

class Arm(MlxArm):
    def __init__(self,model,index,slots):
        super().__init__(model,index,slots)
        self.grouped=_make_grouped_gemv(self._mx,self._swiglu,2048,1408)

    def forward(self,x,ids,weights,handles):
        if ids.shape!=(1,4) or len(handles)!=4:raise ValueError('top4')
        parts=self.grouped(x.reshape(1,1,2048),handles)
        return (parts.reshape(1,4,2048)*weights[...,None]).sum(axis=-2)
