"""Backend-produced launch descriptions with explicit resource argument slots.

The backend owns kernel selection and scalar ABI bytes. Binding only supplies
current resource addresses; no archived pointer or captured node is consumed.
"""
from dataclasses import dataclass
import struct


@dataclass(frozen=True)
class LaunchDescriptor:
    function: int
    library_kernel: bool
    geometry: tuple
    pdl: bool
    arguments: tuple
    roles: tuple

    @classmethod
    def from_backend(cls, values):
        values=tuple(int(v) for v in values)
        if len(values)<11 or values[0] not in (1,2) or values[1]<=0 or values[9] not in (0,1):
            raise ValueError('invalid launch descriptor header')
        # Backend wire uses CUDA config order (grid, block, shared memory).
        # Existing native graph ABI uses (block, grid, shared memory).
        geometry=values[5:8]+values[2:5]+values[8:9]
        if any(v<=0 for v in geometry[:6]) or geometry[6]<0:
            raise ValueError('invalid launch geometry')
        count=values[10];cursor=11;arguments=[];roles=[]
        if not 0<count<=64:raise ValueError('invalid argument count')
        for _ in range(count):
            if cursor+2>len(values):raise ValueError('truncated argument')
            role,size=values[cursor:cursor+2];cursor+=2
            if role not in (-1,0,1,2) or size<=0 or cursor+size>len(values):
                raise ValueError('invalid resource role or ABI size')
            if role>=0 and size!=8:raise ValueError('resource argument must be a pointer')
            raw=values[cursor:cursor+size];cursor+=size
            if any(v<0 or v>255 for v in raw):raise ValueError('invalid argument byte')
            arguments.append(bytes(raw));roles.append(role)
        if cursor!=len(values) or set(r for r in roles if r>=0)!={0,1,2}:
            raise ValueError('incomplete descriptor resources')
        return cls(values[1],values[0]==2,geometry,bool(values[9]),tuple(arguments),tuple(roles))

    def bind(self, resources):
        result=[]
        for role,original in zip(self.roles,self.arguments):
            if role<0:result.append(original);continue
            address=resources.get(role)
            if type(address) is not int or not 0<address<2**64:
                raise ValueError('missing current resource address')
            result.append(struct.pack('<Q',address))
        return tuple(result)

    def check_abi(self, spans):
        if tuple(int(size) for _,size in spans)!=tuple(map(len,self.arguments)):
            raise ValueError('backend descriptor and current function ABI differ')


@dataclass(frozen=True)
class ResourceSlot:
    """A pointer field declared by the backend inside one complete ABI argument."""

    argument: int
    offset: int
    role: int
    delta: int = 0


@dataclass(frozen=True)
class StructuredLaunchDescriptor:
    """Current backend launch with explicit interior pointer fields.

    The backend provides all scalar/aggregate bytes and declares every resource
    field. Only declared fields are rewritten; no captured parameter is decoded.
    """

    function: int
    geometry: tuple[int, ...]
    pdl: bool
    arguments: tuple[bytes, ...]
    slots: tuple[ResourceSlot, ...]

    @classmethod
    def from_backend(cls, values):
        values = tuple(int(v) for v in values)
        if len(values) < 11 or values[0] != 3 or values[1] <= 0 or values[9] not in (0, 1):
            raise ValueError('invalid structured launch header')
        geometry = values[5:8] + values[2:5] + values[8:9]
        if any(v <= 0 for v in geometry[:6]) or geometry[6] < 0:
            raise ValueError('invalid structured launch geometry')
        count, cursor = values[10], 11
        if not 0 < count <= 64:
            raise ValueError('invalid structured argument count')
        arguments, slots = [], []
        for index in range(count):
            if cursor >= len(values):
                raise ValueError('truncated structured argument')
            size = values[cursor]; cursor += 1
            if not 0 < size <= 4096 or cursor + size >= len(values):
                raise ValueError('invalid structured argument size')
            raw = values[cursor:cursor+size]; cursor += size
            if any(not 0 <= v <= 255 for v in raw):
                raise ValueError('invalid structured argument byte')
            arguments.append(bytes(raw))
            slot_count = values[cursor]; cursor += 1
            if not 0 <= slot_count <= 64 or cursor + 3*slot_count > len(values):
                raise ValueError('invalid structured slot count')
            for _ in range(slot_count):
                role, offset, delta = values[cursor:cursor+3]; cursor += 3
                if not 0 <= role <= 255 or not 0 <= offset <= size-8 or not -2**63 <= delta < 2**63:
                    raise ValueError('invalid structured resource slot')
                if any(s.argument == index and offset < s.offset+8 and s.offset < offset+8 for s in slots):
                    raise ValueError('overlapping structured resource slots')
                slots.append(ResourceSlot(index, offset, role, delta))
        if cursor != len(values) or not slots:
            raise ValueError('incomplete structured launch')
        return cls(values[1], geometry, bool(values[9]), tuple(arguments), tuple(slots))

    def bind(self, resources):
        expected = {slot.role for slot in self.slots}
        if set(resources) != expected:
            raise ValueError('structured launch resources differ from backend slots')
        bound = [bytearray(arg) for arg in self.arguments]
        for slot in self.slots:
            address = resources[slot.role]
            if type(address) is not int or not 0 < address < 2**64:
                raise ValueError('invalid current resource address')
            value = address + slot.delta
            if not 0 < value < 2**64:
                raise ValueError('resource address plus backend offset out of range')
            struct.pack_into('<Q', bound[slot.argument], slot.offset, value)
        return tuple(map(bytes, bound))

    def check_abi(self, spans):
        if tuple(int(size) for _,size in spans) != tuple(map(len, self.arguments)):
            raise ValueError('structured descriptor and current function ABI differ')
