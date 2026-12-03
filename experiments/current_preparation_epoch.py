"""Group startup lowering outside the deterministic VMM allocation region."""
from contextlib import contextmanager
from threading import get_ident


@contextmanager
def allocation_preparation_batch(runtime):
    original = runtime.allocation_region_suspended
    thread = get_ident()

    @contextmanager
    def nested():
        if get_ident() != thread:
            with original():
                yield
        else:
            yield

    # Keep collection + empty_cache before resuming VMM, once after providers
    # have retained their live allocations. Native construction may happen
    # inside the phase; publication and normal serving follow its exit.
    with original():
        runtime.allocation_region_suspended = nested
        try:
            yield
        finally:
            runtime.allocation_region_suspended = original
