"""One physical lease for the disposable slots of both execution streams."""
from .fixed_vmm import FixedVMM
from .resource_manifest import Allocation, StorageSpec

SCRATCH_BASE = 0x580000000000
PRIVATE = StorageSpec('prefill.float', 128 << 20, 'uint8', alignment=256, initialization='workspace')


def scratch_plan(activation, workspace):
    # SAVE packs physical slots, never individual aliases. Simultaneously
    # usable streams get disjoint ranges even if their plans are identical.
    slots = {}
    end = 0
    for role, specs in (('decode', activation.slots), ('prefill', activation.slots),
                        ('workspace', workspace.slots), ('private', (PRIVATE,))):
        for spec in specs:
            alignment = max(spec.alignment, 256)
            end = (end + alignment - 1) // alignment * alignment
            slots[role + '/' + spec.name] = [end, spec.nbytes, spec.dtype, spec.initialization]
            end += spec.nbytes
    return dict(version=1, address=SCRATCH_BASE, nbytes=end, slots=slots)


def prime_window(plan, workspace, table_bytes):
    # The eager primer uses the beginning of prefill.float, after the
    # optional shared cuBLAS prefix. Integer attention plans live elsewhere.
    from .blas_workspace import BLAS_BYTES
    bindings = {name: (slot, at) for name, slot, at in workspace.bindings}
    slot, at = bindings['prefill.float']
    start, nbytes, _, _ = plan['slots']['workspace/' + slot]
    prefix = 0
    if 'blas.float' in bindings:
        if bindings['blas.float'] != (slot, at):
            raise ValueError('shared BLAS must be the prefill workspace prefix')
        prefix = BLAS_BYTES
    if at + prefix + table_bytes > nbytes:
        raise ValueError('insufficient prefill workspace for image preparation')
    return start + at, prefix + table_bytes


class _Provider:
    def __init__(self, pool, role):
        self.pool, self.role = pool, role

    def allocate(self, spec, scope):
        t = self.pool.tensor(self.role, spec)
        return Allocation(t.data_ptr(), spec.nbytes, t, scope)

    def initialize(self, spec, allocation, scope):
        pass

    def release(self, allocation):
        # Individual views borrow the pool until both graph sets are destroyed.
        pass


class ResidentScratch:
    def __init__(self, workspace, saved=None, *, prime_bytes=0):
        self.prime_bytes = prime_bytes
        self.workspace, self.saved = workspace, saved
        self.views = {}
        self.mapping = FixedVMM()

    def bind(self, activation):
        self.plan = scratch_plan(activation, self.workspace)
        if self.saved is not None and self.plan != self.saved:
            raise ValueError('resident scratch layout differs from SAVE')
        self.mapping.reserve(SCRATCH_BASE, self.plan['nbytes'])
        if self.prime_bytes:
            self.mapping.commit(*prime_window(self.plan, self.workspace, self.prime_bytes))
        else:
            self.mapping.commit()
        return self.provider('decode')

    def provider(self, role):
        return _Provider(self, role)

    def tensor(self, role, spec=PRIVATE):
        import torch
        key = role + '/' + spec.name
        offset, nbytes, dtype, init = self.plan['slots'][key]
        t = self.mapping.view(offset, nbytes, getattr(torch, dtype))
        if init == 'zero' and not self.prime_bytes:
            t.zero_()
        self.views[key] = t
        return t

    def park(self):
        self.mapping.park()

    def resume(self):
        self.mapping.commit()
        for name, t in self.views.items():
            if self.plan['slots'][name][3] == 'zero':
                t.zero_()

    def close(self):
        self.views.clear()
        self.mapping.release(None)
