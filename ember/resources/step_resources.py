"""Fixed step packets and host planning metadata, owned by the serial worker.

    Shared host packets carry one DMA completion event across every bucket and
    phase. Device reuse is ordered on the worker stream. No registry lookups
    occur in CUDA replay; captured inputs are retained views of fixed fields.
"""
from dataclasses import dataclass

from .resource_manifest import StorageSpec
from .resource_plan import compile_plan
from .resource_schema import ResourceSpec, ResourceUse, OperationSpec
from ember.scheduling.scheduler import host_token

CAPABILITY = 'serial-step-packet-v1'


@dataclass(frozen=True)
class PacketLayout:
    fields: tuple[tuple[str, int], ...]

    @property
    def elements(self):
        return sum(size for _, size in self.fields)

    def views(self, tensor):
        result, offset = {}, 0
        for name, size in self.fields:
            result[name] = tensor.narrow(0, offset, size)
            offset += size
        return result


def packet_plan(layouts, dtype, *, host):
    width = 8 if dtype == 'int64' else 4
    resources, operations, previous = [], [], ()
    for phase, layout in layouts.items():
        resources.append(ResourceSpec(phase, 'step-host' if host else 'step-device',
            StorageSpec(phase, layout.elements * width, dtype, initialization='zero'),
            scope='execution', address='indirect' if host else 'fixed',
            reuse='transient', capability=CAPABILITY))
        write, read = f'{phase}.fill', f'{phase}.consume'
        operations += [OperationSpec(write, (ResourceUse(phase,'discard_write',produces='step'),),after=previous),
                       OperationSpec(read, (ResourceUse(phase,'read',reads='step'),),after=(write,))]
        previous = (read,)
    return compile_plan(resources, operations, share_transients=True, capabilities=(CAPABILITY,))


class StepResources:
    padding_slot = 0

    def __init__(self, max_batch, max_tokens, max_context, block_size, scope, *, device='cuda', adapter_slots=False):
        import torch
        from .resource_runtime import BoundResourceSet, TensorSlotProvider
        self.max_batch, self.max_tokens, self.max_context = max_batch, max_tokens, max_context
        if min(max_batch,max_tokens,max_context,block_size) <= 0 or max_tokens < max_batch:
            raise ValueError('invalid step resource capacity')
        self.layouts = {
            'decode': PacketLayout((('tokens',max_batch), ('positions',max_batch), ('slots',max_batch),
                                   ('lengths',max_batch), ('contexts',max_batch*max_context))),
            'prefill': PacketLayout((('tokens',max_tokens), ('positions',max_tokens), ('slots',max_tokens),
                                    ('rows',max_batch), ('past',max_context))),
        }
        self.decode_elements = 4*max_batch
        if adapter_slots:
            fields = self.layouts['decode'].fields
            self.layouts['decode'] = PacketLayout(fields[:-1]+(('adapters',max_batch),)+fields[-1:])
            self.decode_elements += max_batch
        metadata = PacketLayout((('qo',max_batch+1), ('kv',max_batch+1),
            ('indices',max_batch*((max_context+block_size-1)//block_size)), ('last',max_batch)))
        self.metadata_layout = metadata
        self.cuda = torch.device(device).type == 'cuda'
        self.host = BoundResourceSet(packet_plan(self.layouts,'int64',host=True),scope,
                                    TensorSlotProvider('cpu',pin_memory=self.cuda))
        self.device = BoundResourceSet(packet_plan(self.layouts,'int64',host=False),scope,TensorSlotProvider(device))
        self.metadata = BoundResourceSet(packet_plan({'metadata':metadata},'int32',host=True),scope,
                                        TensorSlotProvider('cpu'))
        self.host_packets, self.device_packets, self.host_views, self.device_views = {}, {}, {}, {}
        for phase,layout in self.layouts.items():
            for bound,packets,views in ((self.host,self.host_packets,self.host_views),
                                       (self.device,self.device_packets,self.device_views)):
                tensor,offset = bound.bind(phase)
                packets[phase] = tensor.narrow(0,offset//8,layout.elements)
                views[phase] = layout.views(packets[phase])
        tensor,offset = self.metadata.bind('metadata')
        self.metadata_tensor = tensor.narrow(0,offset//4,metadata.elements)
        self.metadata_views = metadata.views(self.metadata_tensor)
        self.arrays = {phase:{name:t.numpy() for name,t in views.items()} for phase,views in self.host_views.items()}
        self.metadata_arrays = {name:t.numpy() for name,t in self.metadata_views.items()}
        self.device_views['decode']['lengths'].fill_(1)
        self.event = torch.cuda.Event() if self.cuda else None
        self.in_flight = False

    def description(self):
        return {'version':1, 'layouts':{name:[list(field) for field in layout.fields]
                                        for name,layout in self.layouts.items()},
                'host':self.host.plan.description(), 'device':self.device.plan.description(),
                'metadata':self.metadata.plan.description()}

    def register_resources(self, resources):
        resources.contract('step_resources',self.description())
        for phase in self.layouts:
            resources.tensor(f'step.{phase}.host',self.host_packets[phase],owner='step-input')
            resources.tensor(f'step.{phase}.device',self.device_packets[phase],owner='step-input')
        resources.tensor('step.metadata.host',self.metadata_tensor,owner='attention-metadata')

    def decode_views(self, batch):
        view = self.device_views['decode']
        return dict(token_ids=view['tokens'].narrow(0,0,batch), positions=view['positions'].narrow(0,0,batch),
                    write_slots=view['slots'].narrow(0,0,batch), context_lengths=view['lengths'].narrow(0,0,batch),
                    context_slots=view['contexts'].view(self.max_batch,self.max_context).narrow(0,0,batch))

    def _begin(self, phase, *, elements=None):
        if self.in_flight:
            self.event.synchronize()
            self.in_flight = False
        packet = self.host_packets[phase]
        if elements is not None:
            packet = packet[:elements]
        packet.zero_()
        return self.arrays[phase]

    def _upload(self, phase, *, track_copy=True, elements=None):
        host,device = self.host_packets[phase],self.device_packets[phase]
        if elements is not None:
            host,device = host[:elements],device[:elements]
        device.copy_(host,non_blocking=self.cuda)
        if self.cuda and track_copy:
            self.event.record()
            self.in_flight = True

    def prepare_decode(self, batch, plan, *, dense_context):
        view = self._begin('decode', elements=None if dense_context else self.decode_elements)
        if 'adapters' in view and (ids := getattr(plan,'adapter_slots',())):
            view['adapters'][:len(ids)] = ids
        view['lengths'][:] = 1
        if self.padding_slot and len(plan.tasks) < batch:
            view['slots'][len(plan.tasks):batch] = self.padding_slot
        contexts = view['contexts'].reshape(self.max_batch,self.max_context)
        for row,task in enumerate(plan.tasks):
            view['tokens'][row],view['positions'][row],view['slots'][row] = host_token(task.token_id),task.position,task.write_slot
            view['lengths'][row] = task.context_length
            if dense_context:
                contexts[row,:task.context_length] = task.context_slots
    def fill_decode(self, batch, plan, *, dense_context, track_copy=True, prepared=False):
        if not prepared:
            self.prepare_decode(batch,plan,dense_context=dense_context)
        self._upload('decode',track_copy=track_copy,elements=None if dense_context else self.decode_elements)

    def prepare_prefill(self, chunks, *, sample, single=False):
        view = self._begin('prefill')
        count,rows = 0,0
        for chunk in chunks:
            end = count + len(chunk.token_ids)
            view['tokens'][count:end] = chunk.token_ids
            view['positions'][count:end] = range(chunk.start,chunk.start+len(chunk.token_ids))
            view['slots'][count:end] = chunk.write_slots
            if sample and chunk.sample:
                view['rows'][rows] = end-1
                rows += 1
            count = end
        past = chunks[0].past_slots if single else ()
        view['past'][:len(past)] = past
        return count,rows,len(past)

    def prefill_inputs(self, chunks, *, sample, single=False, prepared=None):
        count,rows,past = (self.prepare_prefill(chunks,sample=sample,single=single)
                           if prepared is None else prepared)
        self._upload('prefill')
        tensors = self.device_views['prefill']
        return tuple(tensors[name].narrow(0,0,length) for name,length in
                     (('tokens',count),('positions',count),('slots',count),('rows',rows),('past',past)))

    def attention_metadata(self, **fields):
        # Every plan call uses non_blocking=False and consumes host metadata
        # before returning. Backend-owned device/int state remains independent.
        self.metadata_tensor.zero_()
        result = []
        for name,values in fields.items():
            self.metadata_arrays[name][:len(values)] = values
            result.append(self.metadata_views[name].narrow(0,0,len(values)))
        return tuple(result)

    def pin_graph(self,bucket):
        self.device.pin_graph(str(bucket),('decode',))

    def unpin_graph(self,bucket):
        self.device.unpin_graph(str(bucket))

    def close(self):
        if self.in_flight:
            self.event.synchronize()
            self.in_flight = False
        self.device.close()
        self.host.close()
        self.metadata.close()
        self.host_packets.clear()
        self.device_packets.clear()
        self.host_views.clear()
        self.device_views.clear()
        self.arrays.clear()
        self.metadata_views.clear()
        self.metadata_arrays.clear()
        self.metadata_tensor = None
