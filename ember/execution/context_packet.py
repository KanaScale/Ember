"""Compact graph ABI. One page table per sequence, including chunked prefill."""
import torch


class ContextPackets:
    def __init__(self,config,layout):
        self.page = layout['page']
        self.short = layout['short']
        self.stride = config.max_batch+layout['max_chunk']
        self.shapes = {}
        for offset,limit in ((0,config.max_context),(self.stride,self.short)):
            pages = (limit+self.page-1)//self.page
            for rows in layout['decode']:
                self.shapes[offset+rows] = rows,False,pages
            for rows in layout['prefill']:
                self.shapes[offset+config.max_batch+rows] = rows,True,pages

    def select(self,key,length):
        return key+self.stride if length<=self.short else key

    def width(self,key):
        rows,prefill,pages = self.shapes[key]
        return 5*rows+pages*(1 if prefill else rows)

    def split(self,packet,key):
        rows,prefill,pages = self.shapes[key]
        flat = packet[0]
        return flat[:rows*5].view(rows,5),flat[rows*5:].view(-1,pages)

    def allocate(self,key):
        packet = torch.zeros(1,self.width(key),dtype=torch.long)
        return packet,*self.split(packet,key)

    def fill(self,row,slots):
        # Physical slot at each page boundary, zero padding names reserved page zero.
        starts = slots[::self.page]
        row[:len(starts)] = torch.as_tensor(starts)

    def forward(self,execution,entry):
        data,starts = self.split(entry.data,entry.batch)
        prefill = self.shapes[entry.batch][1]
        past = (starts[:,:,None]+torch.arange(self.page,device=data.device)).flatten(1)
        return execution.model.run_packet(data,execution.cache,execution.state,prefill,
                                          scores=execution.scores,past=past[0] if prefill else past)
