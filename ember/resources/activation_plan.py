"""Dense TP activation lifetimes, independent of torch and live addresses."""
from .resource_manifest import StorageSpec, _WIDTH
from .resource_schema import ResourceSpec, ResourceUse, OperationSpec
from .resource_plan import compile_plan

CAPABILITY = 'dense-tp-serial-activation-out-v1'


def dense_activation_plan(config, max_tokens, dtype, *, share=True, operator_resources=False, query_view=False):
    """config is rank-local. All consumers finish before the next invocation.

    Attention includes normalization, RoPE, KV write, attention and row reduce;
    gate/up starts only after that whole operation. No graph output is reused.
    """
    if max_tokens <= 0 or dtype not in ('float32', 'bfloat16'):
        raise ValueError('invalid activation capacity or dtype')
    if operator_resources:
        return dense_operator_plan(config, max_tokens, dtype, share=share, query_view=query_view)
    widths = {'qkv': (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim,
              'gate_up': 2 * config.intermediate_size, 'activated': config.intermediate_size}
    resources, operations = [], []
    previous = ()
    for layer in range(config.num_hidden_layers):
        names = {kind: f'activation.{layer}.{kind}' for kind in widths}
        for kind, name in names.items():
            resources.append(ResourceSpec(name, 'dense-activation',
                StorageSpec(name, max_tokens * widths[kind] * _WIDTH[dtype], dtype,
                            alignment=16, initialization='workspace'),
                scope='execution', reuse='transient', capability=CAPABILITY))
        steps = (
            ('qkv', (ResourceUse(names['qkv'], 'discard_write', produces='value'),)),
            ('attention', (ResourceUse(names['qkv'], 'read', reads='value'),)),
            ('gate_up', (ResourceUse(names['gate_up'], 'discard_write', produces='value'),)),
            ('silu', (ResourceUse(names['gate_up'], 'read', reads='value'),
                      ResourceUse(names['activated'], 'discard_write', produces='value'))),
            ('down', (ResourceUse(names['activated'], 'read', reads='value'),)),
        )
        for step, uses in steps:
            name = f'layer.{layer}.{step}'
            operations.append(OperationSpec(name, uses, after=previous))
            previous = (name,)
    return compile_plan(resources, operations, share_transients=share, capabilities=(CAPABILITY,))


def dense_operator_plan(config, max_tokens, dtype, *, share=True, query_view=False):
    """Caller-owned outputs in the existing fastpath residual schedule.

    RoPE still owns its outputs. QKV's V slice survives through KV write;
    Q/K norm outputs survive through RoPE. In-place add-norm uses the existing
    residual/collective owners, not an extra arena output.
    """
    resources, operations = [], []
    previous = ()

    def declare(layer,kind,width):
        name = f'activation.{layer}.{kind}'
        resources.append(ResourceSpec(name,'dense-activation',
            StorageSpec(name,max_tokens*width*_WIDTH[dtype],dtype,
                        alignment=16,initialization='workspace'),
            scope='execution',reuse='transient',capability=CAPABILITY))
        return name

    def step(name,reads=(),writes=()):
        nonlocal previous
        uses = tuple(ResourceUse(n,'read',reads='value') for n in reads)
        uses += tuple(ResourceUse(n,'discard_write',produces='value') for n in writes)
        operations.append(OperationSpec(name,uses,after=previous))
        previous = (name,)

    q_width = config.num_attention_heads*config.head_dim
    k_width = config.num_key_value_heads*config.head_dim
    for layer in range(config.num_hidden_layers):
        prefix = f'layer.{layer}.'
        incoming = ()
        if layer==0:
            initial = declare(layer,'input_norm',config.hidden_size)
            step(prefix+'input_norm',writes=(initial,))
            incoming = (initial,)
        qkv = declare(layer,'qkv',q_width+2*k_width)
        step(prefix+'qkv',incoming,(qkv,))
        if config.qk_norm:
            qn,kn = declare(layer,'q_norm',q_width),declare(layer,'k_norm',k_width)
            step(prefix+'q_norm',(qkv,),(qn,))
            step(prefix+'k_norm',(qkv,),(kn,))
            step(prefix+'rope',(qn,kn))
        else:
            step(prefix+'rope',(qkv,))
        step(prefix+'kv_write',(qkv,))
        attention = declare(layer,'attention',q_width)
        # A strided query still reads QKV as attention writes its output.
        step(prefix+'attention', reads=(qkv,) if query_view else (), writes=(attention,))
        step(prefix+'row_reduce',(attention,))
        gate = declare(layer,'gate_up',2*config.intermediate_size)
        activated = declare(layer,'activated',config.intermediate_size)
        step(prefix+'gate_up',writes=(gate,))
        step(prefix+'silu',(gate,),(activated,))
        step(prefix+'down',(activated,))
    return compile_plan(resources,operations,share_transients=share,capabilities=(CAPABILITY,))
