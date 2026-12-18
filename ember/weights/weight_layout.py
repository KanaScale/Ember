"""Schema-planned immutable parameters; no repacking or lookup during execution."""
import math
import os
import time

from ember.resources.resource_manifest import StorageSpec
from ember.resources.resource_plan import ResourcePlan, compile_plan
from ember.resources.resource_runtime import BoundResourceSet, TensorSlotProvider
from ember.resources.resource_schema import ResourceSpec


class WeightLayout:
    backing = None
    mapping = None

    def _provider(self, device, provider, *, deferred=False, incoming=None):
        if self.backing is None:
            return provider if provider is not None else TensorSlotProvider(device)
        from .weight_vmm import WeightVMM
        self.mapping = WeightVMM(deferred=deferred, incoming=incoming)
        return self.mapping

    def __init__(self, model, scope, device, *, provider=None,fixed=False):
        parameters = list(model.named_parameters(remove_duplicate=False))
        offsets, views, resources, size = {}, {}, [], 0
        for name, parameter in parameters:
            if not parameter.is_meta or not parameter.is_contiguous():
                raise ValueError('weight packing requires contiguous meta parameters before loading')
            if id(parameter) not in offsets:
                size = (size + 255) // 256 * 256
                offsets[id(parameter)] = size
                size += parameter.numel() * parameter.element_size()
            offset = offsets[id(parameter)]
            key = f'packed.weight:{name}'
            resources.append(ResourceSpec(key, 'model', StorageSpec(key,
                parameter.numel() * parameter.element_size(),
                str(parameter.dtype).removeprefix('torch.'), alignment=256,
                alias_of='weights.storage', alias_offset=offset),
                scope='model', restore_content='reload'))
            views[name] = {'offset': offset, 'shape': list(parameter.shape),
                           'dtype': str(parameter.dtype)}
        root = ResourceSpec('weights.storage', 'model', StorageSpec('weights.storage',
            (size + 255) // 256 * 256, 'uint8', alignment=256, initialization='workspace'),
            scope='model', restore_content='reload')
        self.plan = compile_plan([root, *resources], [])
        self.views = views
        if fixed or (str(device).startswith('cuda') and os.environ.get('FOUNDRY_MODE') == 'save'
                and os.environ.get('EMBER_RESIDENT_WEIGHTS') == '1'):
            from .weight_vmm import BACKING
            self.backing = BACKING
        self.bound = BoundResourceSet(self.plan, scope, self._provider(device, provider))
        self._allocate_root(device)
        self._attach(model, parameters)

    def _allocate_root(self, device):
        observe = (str(device).startswith('cuda') and os.environ.get('FOUNDRY_MODE') == 'load'
                   and os.environ.get('EMBER_MODEL_STAGE_PROFILE') == '1')
        if observe:
            import foundry
            before = foundry.get_current_alloc_offset()
        storage, offset = self.bound.bind('weights.storage')
        self.root_ready = time.perf_counter()
        if observe:
            self.cursors = [before, foundry.get_current_alloc_offset()]
        return storage.data_ptr() + offset

    @classmethod
    def restore(cls, saved, addresses):
        """Reconstitute the dedicated weight slot on the host, before CUDA is ready."""
        root = StorageSpec('weights.storage', saved['plan']['slots'][0]['nbytes'],
                           'uint8', alignment=256, initialization='workspace')
        root.validate()
        resources = [ResourceSpec(root.name, 'model', root, scope='model', restore_content='reload')]
        bindings = [(root.name, root.name, 0)]
        views = saved['views']
        base = None
        extents = {}
        end = 0
        for name, view in views.items():
            offset = view['offset']
            kind = view['dtype']
            size = math.prod(view['shape']) * (1 if kind == 'torch.uint8' else 2)
            if (kind not in ('torch.bfloat16', 'torch.uint8') or type(offset) is not int
                    or offset < 0 or offset % 256 or size <= 0 or offset + size > root.nbytes):
                raise ValueError('invalid saved packed weight view')
            if offset in extents:
                if extents[offset] != size:
                    raise ValueError('tied weight extent differs from SAVE')
            else:
                if offset != (end + 255) // 256 * 256:
                    raise ValueError('weight extent differs from packed layout')
                extents[offset] = size
                end = offset + size
            key = f'packed.weight:{name}'
            spec = StorageSpec(key, size, kind.removeprefix('torch.'), alignment=256,
                               alias_of=root.name, alias_offset=offset)
            resources.append(ResourceSpec(key, 'model', spec, scope='model', restore_content='reload'))
            bindings.append((key, root.name, offset))
            # SAVE may omit the second name of a tied parameter.
            address = addresses.get('weight:' + name)
            if address is not None:
                if base is None:
                    base = address - offset
                elif address - offset != base:
                    raise ValueError('inconsistent packed weight addresses')
        self = cls.__new__(cls)
        self.views = views
        self.plan = ResourcePlan(tuple(resources), (), (root,), tuple(bindings), 'dedicated')
        if 'backing' in saved:
            from .weight_vmm import BACKING
            if saved['backing'] != BACKING or base != BACKING['address']:
                raise ValueError('unsupported weight mapping in archive')
            self.backing = BACKING
        if base is None or (end + 255) // 256 * 256 != root.nbytes or self.description() != saved:
            raise ValueError('unsupported packed weight layout')
        self.expected_base = base
        return self

    def allocate(self, scope, device, *, provider=None, deferred=False, incoming=None):
        if deferred and self.backing is None:
            raise ValueError('prepare_image requires a resident weight SAVE')
        source = self._provider(device, provider, deferred=deferred, incoming=incoming)
        self.bound = BoundResourceSet(self.plan, scope, source)
        if self._allocate_root(device) != self.expected_base:
            self.bound.close()
            raise ValueError('weight storage base differs from SAVE')

    def tensors(self):
        """Bind the image directly to ordinary BF16 views, including tied aliases."""
        self.views_begin = time.perf_counter()
        storage, start = self.bound.bind('weights.storage')
        import torch
        data = storage.view(torch.bfloat16)
        views = {k: data.narrow(0, (start + v['offset']) // 2, math.prod(v['shape'])).view(v['shape'])
                 for k, v in self.views.items()}
        self.views_end = time.perf_counter()
        return views

    def attach(self, model):
        parameters = list(model.named_parameters(remove_duplicate=False))
        if len(parameters) != len(self.views):
            raise ValueError('weight parameter count differs from SAVE')
        self._attach(model, parameters, restored=True)

    def _attach(self, model, parameters, *, restored=False):
        from torch import nn
        self.views_begin = time.perf_counter()
        replacements = {}
        owners = {}
        for name, parameter in parameters:
            if restored:
                info = self.views[name]
                offset = info['offset']
                if (not parameter.is_meta or not parameter.is_contiguous()
                        or list(parameter.shape) != info['shape'] or str(parameter.dtype) != info['dtype']
                        or owners.setdefault(offset, id(parameter)) != id(parameter)):
                    raise ValueError('weight view or alias differs from SAVE')
                if id(parameter) in replacements and replacements[id(parameter)].data_ptr() != self.expected_base + offset:
                    raise ValueError('tied parameter offset differs from SAVE')
            if id(parameter) not in replacements:
                storage, offset = self.bound.bind(f'packed.weight:{name}')
                view = storage.narrow(0, offset, parameter.numel() * parameter.element_size())
                replacements[id(parameter)] = nn.Parameter(
                    view.view(parameter.dtype).view(parameter.shape),
                    requires_grad=parameter.requires_grad)
            parent, _, leaf = name.rpartition('.')
            model.get_submodule(parent)._parameters[leaf] = replacements[id(parameter)]
        self.views_end = time.perf_counter()

    def description(self):
        result = {'version': 1, 'alignment': 256, 'views': self.views, 'plan': self.plan.description()}
        if self.backing is not None:
            result['backing'] = self.backing
        return result

    def pin_graph(self, bucket):
        self.bound.pin_graph(str(bucket), ('weights.storage',))

    def unpin_graph(self, bucket):
        self.bound.unpin_graph(str(bucket))

    def close(self):
        self.bound.close()
