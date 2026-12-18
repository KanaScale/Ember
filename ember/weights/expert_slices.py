"""Expert checkpoint slices. Imported only by the sparse decoder loader."""
import re


EXPERT_KEY = re.compile(r'(model\.layers\.\d+\.mlp)\.experts\.(\d+)\.(gate|up|down)_proj\.weight')


class ExpertSlices:
    def __init__(self, model, parameters):
        self.width = model.config.moe_intermediate_size
        self.hidden = model.config.hidden_size
        self.parameters = parameters
        self.ranges = {name: (module.expert_start, module.expert_count, getattr(module,'logical_slots',()))
                       for name, module in model.named_modules() if hasattr(module, 'expert_start')}

    @staticmethod
    def keys(name, count):
        prefix, projection = name.rsplit('.', 1)
        kind = 'scale' if projection.endswith('_scale') else 'weight'
        parts = ('gate', 'up') if projection.removesuffix('_scale') == 'gate_up_proj' else ('down',)
        return (f'{prefix}.{expert}.{part}_proj.{kind}'
                for expert in range(count) for part in parts)

    def local_slice(self, name, source):
        scale = name.endswith('.scale')
        expert = EXPERT_KEY.fullmatch(name.removesuffix('.scale')+'.weight' if scale else name)
        prefix, global_index, part = expert.group(1), int(expert.group(2)), expert.group(3)
        first, local_count, slots = self.ranges[prefix]
        if slots:
            global_index = slots[global_index]
        if not first <= global_index < first + local_count:
            return None
        local_index = global_index - first
        if part == 'down':
            target = f'{prefix}.experts.down_proj'
            rows = (slice(local_index, local_index + 1), slice(None), slice(None))
        else:
            target = f'{prefix}.experts.gate_up_proj'
            if self.parameters[target].ndim == 5:
                half = 1 if part == 'gate' else 0
                rows = (slice(local_index, local_index + 1), slice(None),
                        slice(half, half + 1), slice(None), slice(None))
            else:
                offset = 0 if part == 'gate' else self.width
                rows = (slice(local_index, local_index + 1),
                        slice(offset, offset + self.width), slice(None))
        if scale:
            target += '_scale'
        tensor = source.get_slice(name)[:].unsqueeze(0)
        if (tensor.element_size()==1) != (self.parameters[target].element_size()==1):
            raise ValueError('expert storage dtype mismatch')
        if part != 'down' and self.parameters[target].ndim == 5:
            tensor = tensor.reshape(1, self.width // 32, 1, 32, self.hidden)
        if tuple(tensor.shape) != tuple(self.parameters[target][rows].shape):
            raise ValueError(f'EP shape mismatch for {name}')
        return target, rows, tensor
