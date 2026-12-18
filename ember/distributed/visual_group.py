"""Rank-local image leases. The coordinator owns geometry and scheduling only."""
from ember.models.dynamic_vision import VisionPlan


class GroupVision(VisionPlan):
    def __init__(self,c,codec,group):
        super().__init__(c,codec)
        self.group,self.placement=group,c.vision_placement
        self.stats={}

    def bind_many(self,items):
        factor=self.settings['patch_size']*self.settings['merge_size']
        rows=[(i,id(v),v) for i,(v,cancelled) in enumerate(items) if not cancelled()]
        if not rows:
            return {}
        for _,_,v in rows:
            v.lengths=[(h//factor)*(w//factor) for _,_,_,h,w in v.spans]
        # Only the encoder receives the image bytes. All ranks get identical
        # slot IDs, grid lengths, positions and content identities.
        peers=None
        if self.placement=='owner':
            from copy import copy
            peers=[]
            for index,key,v in rows:
                meta=copy(v)
                meta.spans=[(pos,k,None,h,w) for pos,k,_,h,w in v.spans]
                peers.append((index,key,meta))
        replies=self.group.call('images',rows,peers=peers)
        failed=replies[0]['failed']
        if any(r['failed']!=failed for r in replies):
            raise RuntimeError('inconsistent image binding')
        self.stats=dict(replies[0]['stats'],ranks=replies)
        for _,_,v in rows:
            v.spans.clear()
            v.bound=True
        return {i:ValueError('invalid image payload') for i in failed}

    def release(self,visual):
        if getattr(visual,'bound',False):
            self.group.call('release_image',id(visual))
        super().release(visual)

    def report(self):
        return {**self.stats,'placement':self.placement,'budget':self.budget,'active_tokens':self.active,
                'peak_tokens':self.peak,'deferrals':self.deferrals}


class RankVision:
    def __init__(self,c,execution,rank):
        from ember.models.dynamic_vision import DynamicVision
        self.e=execution
        self.live={}
        self.owner=c.vision_placement=='owner'
        self.encoder=DynamicVision(c,None,execution.model) if not self.owner or rank==0 else None
        self.bytes=0

    def bind(self,rows):
        import torch
        import torch.distributed as dist
        # Copy the descriptor before the encoder replaces raw spans by features.
        spans=[v.spans for _,_,v in rows]
        failed=self.encoder.bind_many([(v,lambda:False) for _,_,v in rows]) if self.encoder else {}
        if self.owner:
            bad=torch.tensor([i in failed for i in range(len(rows))],dtype=torch.int32)
            dist.broadcast(bad,0)
            failed={i for i,x in enumerate(bad.tolist()) if x}
            shared={}
            model=self.e.model
            comm=model.collective
            width=model.embed.size(1)
            tile=comm.buffer.numel()//width
            for j,(_,_,v) in enumerate(rows):
                if j in failed:
                    continue
                features=[]
                for index,(offset,key,raw,h,w) in enumerate(spans[j]):
                    if key not in shared:
                        count=v.lengths[index]
                        src=v.spans[index][1] if self.encoder else model.embed.new_zeros((count,width))
                        # Every non-owner contributes zeros to the existing TP collective.
                        shared[key]=torch.cat([comm.all_reduce(t).clone() for t in src.split(tile)])
                        self.bytes+=src.nbytes
                    features.append((offset,shared[key]))
                v.spans=features
        for j,(_,key,v) in enumerate(rows):
            if j not in failed:
                self.live[key]=v
        return dict(failed=[rows[i][0] for i in sorted(failed)],feature_bytes=self.bytes,
                    stats=self.encoder.report() if self.encoder else {})

    def release(self,key):
        self.live.pop(key,None)

    def chunk(self,chunk,key):
        result=self.live[key].chunk(chunk,self.e)
        return result,self.e.state.position[chunk.request_id]
