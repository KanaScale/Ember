"""One expert group with contiguous, independent attention subgroups."""
import torch
import torch.distributed as dist

from .collective import Collective


class GroupedCollective(Collective):
    def __init__(self,group,capacity,dtype,*,topology,tp,gather_capacity,route_slots=0):
        # FP32 route slots reuse the EP buffer, never the smaller attention buffer.
        self.route_slots = route_slots
        scale = route_slots*(4//dtype.itemsize) if route_slots else 1
        super().__init__(group,capacity*scale,dtype,topology=topology,gather_capacity=gather_capacity)
        self.attention_owner, lane = divmod(self.rank,tp)
        self.attention = Collective(None,capacity,dtype,topology=(lane,tp),fastpath=True)
        self.owners = self.world_size//tp

    def prepare(self,**kwargs):
        tp = self.attention.world_size
        for start in range(0,self.world_size,tp):
            group = dist.new_group(list(range(start,start+tp)),backend='gloo')
            if start//tp==self.attention_owner:
                self.attention.bind_group(group)
        self.attention.prepare()
        super().prepare(**kwargs)

    def all_gather(self,value):
        # Decode rows belong to a TP group. Only lane zero contributes each
        # row to the EP reduction. The input is consumed before the next gather.
        table = self.gather_buffer[:self.owners*value.numel()]
        table.zero_()
        rows = table.view(self.owners,*value.shape)
        if self.attention.rank==0:
            rows[self.attention_owner].copy_(value)
        self._reduce(table)
        return rows

    def routes(self):
        return dict(super().routes(),attention=self.attention.routes(),
                    owners=self.owners,gather='leader-sum' if self.gather_capacity else 'shared')

    def register_resources(self,resources):
        super().register_resources(resources)
        a = self.attention
        resources.contract('attention_group',dict(version=1,owner=self.attention_owner,
            lane=a.rank,width=a.world_size,routes=self.routes()))
        resources.tensor('attention:buffer',a.buffer,owner='tp-collective',content='external')
        resources.handle('attention:rendezvous',a,owner='tp-collective',
            pointers={name.replace('tp:','attention:'):ptr for name,ptr in a.pointers().items()
                      if name!='tp:buffer'})

    def reset_for_restore(self):
        self.attention.reset_for_restore()
        super().reset_for_restore()

    def close(self):
        self.attention.close()
        super().close()
