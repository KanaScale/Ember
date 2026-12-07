"""Verify prepared norm dispatch against the installed public GPU operations."""
import argparse
import json
from pathlib import Path
import torch
import flashinfer.norm as reference
from ember.models.prepared_norm import PreparedNorm


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    prepared=PreparedNorm('cuda:0');torch.manual_seed(42);checks=[]
    for rows,width in ((1,5120),(192,5120),(1,128),(3072,128)):
        x=torch.randn(rows,width,device='cuda',dtype=torch.bfloat16)
        weight=torch.randn(width,device='cuda',dtype=torch.bfloat16)
        expected=reference.rmsnorm(x,weight,1e-6)
        actual=prepared.rmsnorm(x,weight,1e-6)
        assert torch.equal(expected,actual)
        residual=torch.randn_like(x)
        a,b=x.clone(),x.clone();ra,rb=residual.clone(),residual.clone()
        reference.fused_add_rmsnorm(a,ra,weight,1e-6)
        prepared.add(b,rb,weight,1e-6)
        assert torch.equal(a,b) and torch.equal(ra,rb)
        checks.append({'rows':rows,'width':width,'rmsnorm_exact':True,'add_rmsnorm_and_residual_exact':True})
    torch.cuda.synchronize()
    args.out.write_text(json.dumps({'passed':True,'contract':prepared.contract,'checks':checks},indent=2))


if __name__=='__main__':main()
