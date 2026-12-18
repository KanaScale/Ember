"""Scheduling hooks used only for archived per-window residency."""
from ember.scheduling.scheduler import Scheduler
from .window_plan import WindowPrefix


class WindowScheduler(Scheduler):
    def __init__(self,**options):
        super().__init__(**options)
        self.prefix = WindowPrefix(self.blocks,self.block_size)

    def _take_copies(self):
        copies = super()._take_copies()
        if copies:
            self.blocks.residency.copy_pins.update(c.source for c in copies)
        return copies

    def complete_copies(self,copies):
        super().complete_copies(copies)
        if copies:
            self.blocks.residency.copy_pins.difference_update(c.source for c in copies)

    def _enqueue(self,request):
        # Recomputed requests can own entirely different pages.
        request.window_cursor = {}
        super()._enqueue(request)
