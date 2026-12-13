"""One accepted worker command, followed by CPU scheduling of its successor.

The acknowledgement is an ordered-queue receipt, not a device completion. Every next
worker command drains this fence before touching backend state or KV mappings.
"""


class WorkerPipeline:
    def __init__(self, event):
        self.event = event
        self.pending = False
        self.submissions = 0
        self.fences = 0

    def submit(self, stream):
        self.event.record(stream)
        self.pending = True
        self.submissions += 1

    def drain(self):
        if self.pending:
            self.event.synchronize()
            self.pending = False
            self.fences += 1
