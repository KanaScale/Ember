"""Address ownership follows graph lifetime. Activation owns weight pages."""
from ember.resources.fixed_vmm import FixedVMM
from ember.resources.resource_manifest import Allocation

WEIGHT_BASE = 0x500000000000
BACKING = {'version': 1, 'kind': 'cuda-vmm', 'address': WEIGHT_BASE}


class WeightVMM(FixedVMM):
    incoming = None

    def __init__(self, *, deferred=False, incoming=None):
        super().__init__()
        self.deferred = deferred
        self.incoming = incoming

    def allocate(self, spec, scope):
        import torch
        try:
            if self.incoming is not None:
                self.incoming.adopt(self, spec.nbytes)
            else:
                self.reserve(WEIGHT_BASE, spec.nbytes)
                if not self.deferred:
                    self.commit()
            tensor = self.view(0, spec.nbytes, torch.uint8)
            return Allocation(self.base, spec.nbytes, tensor, scope)
        except BaseException:
            self.release(None)
            raise

    def release(self, allocation):
        if self.incoming is not None:
            self.incoming.close()
            self.incoming = None
        super().release(allocation)

    def initialize(self, spec, allocation, scope):
        # Native transfer initializes every logical byte before Ready.
        pass
