"""Schema-planned immutable parameters; no repacking or lookup during execution."""
import torch
from torch import nn

from ember.resources.resource_manifest import StorageSpec
from ember.resources.resource_plan import compile_plan
from ember.resources.resource_runtime import BoundResourceSet, TensorSlotProvider
from ember.resources.resource_schema import ResourceSpec


class WeightLayout:
    def __init__(self, model, scope, device, *, provider=None):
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
        self.bound = BoundResourceSet(self.plan, scope,
            provider if provider is not None else TensorSlotProvider(device))
        replacements = {}
        for name, parameter in parameters:
            if id(parameter) not in replacements:
                storage, offset = self.bound.bind(f'packed.weight:{name}')
                view = storage.narrow(0, offset, parameter.numel() * parameter.element_size())
                replacements[id(parameter)] = nn.Parameter(
                    view.view(parameter.dtype).view(parameter.shape),
                    requires_grad=parameter.requires_grad)
            parent, _, leaf = name.rpartition('.')
            model.get_submodule(parent)._parameters[leaf] = replacements[id(parameter)]

    def description(self):
        return {'version': 1, 'alignment': 256, 'views': self.views,
                'plan': self.plan.description()}

    def pin_graph(self, bucket):
        self.bound.pin_graph(str(bucket), ('weights.storage',))

    def unpin_graph(self, bucket):
        self.bound.unpin_graph(str(bucket))

    def close(self):
        self.bound.close()
