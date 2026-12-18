"""Per-layer receptive fields. Loaded only for a checkpoint with local attention."""
from .kv_cache import PagedKVStore


def resolve_windows(raw, override=None):
    """Use zero for global layers. Positive sizes include the current token."""
    count = raw['num_hidden_layers']
    if override is not None:
        sizes = tuple(override)
        if len(sizes)==1:
            sizes *= count
    else:
        kinds = raw.get('layer_types')
        if kinds is None:
            first = raw.get('max_window_layers',0)
            kinds = ['sliding_attention' if i>=first else 'full_attention' for i in range(count)]
        if not set(kinds) <= {'full_attention','sliding_attention'}:
            raise ValueError('unsupported attention layer type')
        span = raw.get('sliding_window')
        if 'sliding_attention' in kinds and (type(span)!=int or span<=0):
            raise ValueError('missing positive sliding_window')
        sizes = tuple(span if kind=='sliding_attention' else 0 for kind in kinds)
    if len(sizes)!=count or any(type(n)!=int or n<0 for n in sizes):
        raise ValueError('expected one nonnegative attention window per layer')
    return sizes if any(sizes) else ()


class LayerPages(tuple):
    """A FlashInfer KV tuple with its precomputed layer dispatch index."""


class WindowedKVStore(PagedKVStore):
    def __init__(self, geometry, *, windows, **options):
        super().__init__(geometry, **options)
        self.windows = windows
        self.groups = tuple(sorted(set(windows)))
        self._pages = []
        for layer, span in enumerate(windows):
            pages = LayerPages(super().paged(layer))
            pages.group = self.groups.index(span)
            pages.window = span
            self._pages.append(pages)

    def paged(self,layer):
        return self._pages[layer]

    def register_resources(self,resources):
        super().register_resources(resources)
        resources.contract('attention_windows',dict(version=1, windows=list(self.windows),
                           groups=list(self.groups), pages='shared-absolute'))

    def close(self):
        self._pages.clear()
        super().close()


class LayerAttention:
    """Reuse the immutable page indices and serial float scratch, never a second group's plan."""
    def __init__(self, factory, groups):
        self.groups = groups
        self.planners = [factory() for _ in groups]

    def __getattr__(self,name):
        return getattr(self.planners[0],name)

    @property
    def prefer_fa2(self):
        return self.planners[0].prefer_fa2

    @prefer_fa2.setter
    def prefer_fa2(self,value):
        for planner in self.planners:
            planner.prefer_fa2 = value

    def plan(self,*args,**kwargs):
        for size,planner in zip(self.groups,self.planners):
            planner.plan(*args,window_left=size-1,**kwargs)

    def run(self,q,pages,**kwargs):
        return self.planners[pages.group].run(q,pages,**kwargs)
