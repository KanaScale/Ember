"""Numerical checks for grouped native 8-bit dot products on the deployment GPU."""


def check(folder):
    import torch
    from ember.models.w8a8_kernel import linear
    from experiments.startup_fairness import write
    torch.manual_seed(2017)
    results = []
    for fp8 in (True,False):
        for rows in (1,64,129):
            k,n,g = 5120,192,128
            x = torch.randn(rows,k,device='cuda',dtype=torch.bfloat16)
            w = torch.randn(n,k,device='cuda')
            bound = 448 if fp8 else 127
            def quant(a):
                v = a.float().reshape(len(a),-1,g)
                s = (v.abs().amax(-1)/bound).clamp_min(1e-12)
                q = (v/s[:,:,None]).clamp(-bound,bound)
                code = q.to(torch.float8_e4m3fn) if fp8 else q.round().to(torch.int8)
                return code,s
            q,s = quant(x)
            b,sw = quant(w)
            sw = sw.bfloat16()
            codes = b.view(torch.uint8) if fp8 else (b.int()+128).byte()
            output = linear(x,codes.reshape(n,k),sw,g,fp8)
            a = (q.float()*s[:,:,None]).reshape(rows,k)
            ref = (a@(b.float()*sw.float()[:,:,None]).reshape(n,k).T).bfloat16()
            diff = ((output.float()-ref.float()).norm()/ref.float().norm()).item()
            assert diff<.003,(fp8,rows,diff)
            results.append(dict(kind='fp8' if fp8 else 'int8',rows=rows,relative=diff))
    write(folder/'native-dot.json',results)
