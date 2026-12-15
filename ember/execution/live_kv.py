"""Runtime FA2 split plan for the live prefix of a fixed decode graph."""
from struct import pack_into


def split_pages(pages, capacity, minimum):
    """Smallest uniform page chunk fitting one query tile per live row."""
    low, high = minimum, max(pages)
    while low < high:
        mid = (low + high) // 2
        if sum((n + mid - 1) // mid for n in pages) > capacity:
            low = mid + 1
        else:
            high = mid
    return low


def pack(buf, layout, page_size, indptr, live):
    """Write the audited FA2 PrefillPlanInfo arrays, all offsets in bytes."""
    capacity, batch = layout[:2]
    pages = [indptr[i+1] - indptr[i] for i in range(live)]
    chunk = split_pages(pages, capacity, max(128 // page_size, 1))
    requests, tiles, offsets = [], [], [0]
    for row, count in enumerate(pages):
        splits = (count + chunk - 1) // chunk
        requests.extend([row] * splits)
        tiles.extend(range(splits))
        offsets.append(len(requests))
    work = len(requests)
    offsets.extend([work] * (batch - live))
    # Merge writes zero for empty segments. Keep its output extent and the
    # captured qo_indptr unchanged. No CTA reads the dummy page table entries.
    pack_into('<i', buf, layout[2], batch)
    pack_into(f'<{work}i', buf, layout[4], *requests)
    buf[layout[5]:layout[5]+4*work] = bytes(4*work)
    pack_into(f'<{work}i', buf, layout[6], *tiles)
    for start in (layout[7], layout[8]):
        pack_into(f'<{batch+1}i', buf, start, *offsets)
    pack_into('<i', buf, layout[9], chunk * page_size)
    mask = layout[12]
    buf[mask:mask+capacity] = bytes([1])*work + bytes(capacity-work)


class LiveKV:
    def __init__(self, wrapper, page_size):
        self.layout = tuple(wrapper._plan_info)
        self.page_size = page_size
        size = self.layout[12] + self.layout[0]
        self.device = wrapper._int_workspace_buffer[:size]
        self.host = wrapper._pin_memory_int_workspace_buffer[:size]
        self.buf = memoryview(self.host.numpy()).cast('B')
        self.calls = 0

    def upload(self, entry, live, indptr, indices, last):
        pack(self.buf, self.layout, self.page_size, indptr.tolist(), live)
        entry.page_indptr.copy_(indptr, non_blocking=True)
        entry.last_page_len.copy_(last, non_blocking=True)
        entry.page_indices[:len(indices)].copy_(indices, non_blocking=True)
        # Same stream and host-consumption boundary as the standard plan.
        self.device.copy_(self.host)
        self.calls += 1


def bind_live_kv(execution, entries):
    """Only the qualified TC path with fixed split scratch and merge is eligible."""
    if not execution.tensor_core_decode:
        return {}
    geom = execution.cache.geometry
    group = execution.model.config.num_attention_heads // geom.kv_heads
    plans = {}
    for batch, entry in entries.items():
        w = entry.decode_attention
        p = w._plan_info
        if (batch > 1 and w._backend == 'fa2' and len(p)==15 and p[13] and p[14]
                and p[0]>=batch and p[1]==batch and p[3]>=group):
            plans[batch] = LiveKV(w, geom.block_size)
    return plans
