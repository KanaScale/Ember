"""Matrix-call semantics, before cuBLAS lowers them to opaque kernel arguments."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math

SGLANG_OPERATORS=frozenset(('sglang.fused_inplace_qknorm.default','sglang.apply_rope_inplace.default',
    'sglang.store_cache.default','sglang._run_activation_inplace.default'))


@dataclass(frozen=True)
class TensorView:
    resource: str
    offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str = 'bfloat16'

    def validate(self):
        if (not self.resource or type(self.offset) is not int or self.offset < 0
                or not 1<=len(self.shape)<=4 or len(self.stride)!=len(self.shape)
                or self.dtype not in ('bfloat16','float32','int32','int64')
                or any(type(n) is not int or n<=0 for n in (*self.shape,*self.stride))):
            raise ValueError('unsupported matrix view')

    @property
    def bytes_required(self):
        self.validate()
        width={'bfloat16':2,'float32':4,'int32':4,'int64':8}[self.dtype]
        return self.offset + width * (1 + sum((n-1)*s for n,s in zip(self.shape,self.stride)))


@dataclass(frozen=True)
class MatrixView(TensorView):
    def validate(self):
        super().validate()
        if len(self.shape)!=2 or self.dtype!='bfloat16':
            raise ValueError('unsupported matrix view')


def resolve_views(views,resources,rank,generation):
    resolved=[]
    for view in views:
        resource=resources.get(view.resource)
        if (resource is None or resource['rank']!=rank or resource['generation']!=generation
                or resource['nbytes']<view.bytes_required or resource['address']<=0
                or resource['address']+resource['nbytes']>2**64):
            raise ValueError('missing, stale, wrong-rank or insufficient tensor resource')
        resolved.append(resource['address']+view.offset)
    return tuple(resolved)


def call_document(call):
    call.validate()
    # These fixed schemas contain scalar fields and immutable tensor views.
    # Avoid dataclasses.asdict's recursive deepcopy for every parsed call.
    def view(v):
        return dict(resource=v.resource, offset=v.offset, shape=v.shape,
                    stride=v.stride, dtype=v.dtype)
    if type(call) is GemmCall:
        value=dict(left=view(call.left),right=view(call.right),output=view(call.output),operator=call.operator)
    elif type(call) is CopyCall:
        value=dict(source=view(call.source),destination=view(call.destination),operator=call.operator)
    elif type(call) is OperatorCall:
        # Preserve document isolation for its mutable argument dictionaries.
        from copy import deepcopy
        value=dict(operator=call.operator,schema=call.schema,tensors=tuple(view(v) for v in call.tensors),
                   arguments=deepcopy(call.arguments),keywords=deepcopy(call.keywords))
    else:
        value=asdict(call)
    return dict(version=1,call=value,identity=hashlib.sha256(
        json.dumps(value,sort_keys=True).encode()).hexdigest())


@dataclass(frozen=True)
class CopyCall:
    source: TensorView
    destination: TensorView
    operator: str='aten.copy_'

    @property
    def views(self):
        return self.source,self.destination

    def validate(self):
        for v in self.views: v.validate()
        if self.operator!='aten.copy_' or self.source.shape!=self.destination.shape or self.source.dtype!=self.destination.dtype:
            raise ValueError('unsupported copy geometry or conversion')

    def resolve(self,resources,rank,generation):
        self.validate()
        return resolve_views(self.views,resources,rank,generation)

    def document(self):
        return call_document(self)


@dataclass(frozen=True)
class OperatorCall:
    operator: str
    schema: str
    tensors: tuple[TensorView,...]
    arguments: tuple
    keywords: dict

    @property
    def views(self): return self.tensors

    def validate(self):
        if self.operator not in SGLANG_OPERATORS or not self.schema:
            raise ValueError('unsupported operator interface')
        for v in self.views: v.validate()
        def walk(value):
            if isinstance(value,dict):
                if set(value)!={'tensor'} or type(value['tensor']) is not int or not 0<=value['tensor']<len(self.views):
                    raise ValueError('invalid tensor argument reference')
            elif isinstance(value,(list,tuple)):
                for v in value: walk(v)
            elif value is not None and type(value) not in (str,bool,int,float):
                raise ValueError('unsupported operator argument')
            elif type(value) is float and not math.isfinite(value):
                raise ValueError('non-finite operator argument')
        walk(self.arguments)
        for key,value in self.keywords.items():
            if not isinstance(key,str): raise ValueError('invalid keyword')
            walk(value)

    def resolve(self,resources,rank,generation):
        self.validate()
        return resolve_views(self.views,resources,rank,generation)

    def invocation(self,tensors):
        self.validate()
        if len(tensors)!=len(self.views): raise ValueError('incomplete operator operands')
        def walk(value):
            if isinstance(value,dict): return tensors[value['tensor']]
            if isinstance(value,(list,tuple)): return [walk(v) for v in value]
            return value
        return tuple(walk(v) for v in self.arguments),{k:walk(v) for k,v in self.keywords.items()}

    def document(self): return call_document(self)


@dataclass(frozen=True)
class GemmCall:
    left: MatrixView
    right: MatrixView
    output: MatrixView
    operator: str = 'aten.mm'

    @property
    def views(self):
        return self.left,self.right,self.output

    def validate(self):
        for view in (self.left,self.right,self.output):
            view.validate()
        if (self.operator!='aten.mm' or self.left.shape[1]!=self.right.shape[0]
                or self.output.shape!=(self.left.shape[0],self.right.shape[1])):
            raise ValueError('GEMM dimensions or operator mismatch')

    def resolve(self, resources, rank, generation):
        self.validate()
        return resolve_views(self.views,resources,rank,generation)

    def document(self):
        return call_document(self)
