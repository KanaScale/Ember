"""Free logical pages packed into the physical groups declared by KV schema."""


class PackedFreePages:
    def __init__(self, blocks, group_size, max_groups=None):
        self.group_size = group_size
        self.full = [(1 << min(group_size, blocks - start)) - 1
                     for start in range(0, blocks, group_size)]
        self.full[0] &= ~1  # The graph padding page is never allocated.
        self.free = self.full.copy()
        self.partial = int(bool(self.free[0]))  # Physical group zero is pinned.
        self.empty = sum(1 << g for g in range(1, len(self.free)) if self.free[g])
        self.count = blocks - 1
        self.max_groups = len(self.free) if max_groups is None else min(max_groups,len(self.free))
        self.capacity = min(self.count,self.max_groups*group_size-1)
        self.live_groups = 1
        self.free_live = self.free[0].bit_count()

    def __len__(self):
        return min(self.count,self.free_live+(self.max_groups-self.live_groups)*self.group_size)

    def __contains__(self, page):
        group, offset = divmod(page, self.group_size)
        return bool(self.free[group] & (1 << offset))

    def lookahead_groups(self, pages, limit=4):
        """Preview backing for future pages without assigning logical pages."""
        remaining = pages - self.free_live
        empty, groups = self.empty, []
        limit = min(limit, self.max_groups - self.live_groups)
        while remaining > 0 and empty and len(groups) < limit:
            bit = empty & -empty
            group = bit.bit_length() - 1
            groups.append(group)
            remaining -= self.free[group].bit_count()
            empty ^= bit
        return tuple(groups)

    def popleft(self):
        # Fill a live group's holes before opening an entirely free group.
        candidates = self.partial or self.empty
        group = (candidates & -candidates).bit_length() - 1
        group_bit = 1 << group
        opening = bool(self.empty & group_bit)
        self.empty &= ~group_bit
        page_bit = self.free[group] & -self.free[group]
        self.free[group] ^= page_bit
        if self.free[group]:
            self.partial |= group_bit
        else:
            self.partial &= ~group_bit
        self.count -= 1
        if opening:
            self.live_groups += 1
            self.free_live += self.free[group].bit_count()
        else:
            self.free_live -= 1
        return group * self.group_size + page_bit.bit_length() - 1

    def append(self, page):
        group, offset = divmod(page, self.group_size)
        group_bit = 1 << group
        self.free[group] |= 1 << offset
        if group and self.free[group] == self.full[group]:
            self.partial &= ~group_bit
            self.empty |= group_bit
            self.live_groups -= 1
            self.free_live -= self.free[group].bit_count()-1
        else:
            self.partial |= group_bit
            self.free_live += 1
        self.count += 1
