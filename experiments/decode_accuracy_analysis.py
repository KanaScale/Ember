"""Compare fixed-prefix outputs to independent references (CPU only)."""
import argparse,json,statistics
from pathlib import Path
import torch


def rows(actual,ref,targets=None):
    a,b=actual.double(),ref.double();error=a-b
    lp=a.log_softmax(-1);lr=b.log_softmax(-1);top=b.topk(2,-1)
    result=[]
    for i in range(len(a)):
        r={'nrmse':(error[i].square().mean()/b[i].square().mean()).sqrt().item(),
           'maxabs':error[i].abs().max().item(),'argmax':int(a[i].argmax()),'ref_argmax':int(top.indices[i,0]),
           'ref_margin':float(top.values[i,0]-top.values[i,1]),'kl':float((lr[i].exp()*(lr[i]-lp[i])).sum()),
           'top':[(int(k),float(a[i,k])) for k in a[i].topk(5).indices]}
        if targets is not None:r['target_nll']=float(-lp[i,targets[i]]);r['ref_target_nll']=float(-lr[i,targets[i]])
        result.append(r)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args();root=args.root
    cases=json.loads((root/'oracle/cases.json').read_text());ref=torch.load(root/'oracle/fp32.pt',weights_only=True)
    variants={name:torch.load(root/f'audit/{name}.pt',weights_only=True) for name in ('legacy','push_only','prepare_only','attention_only','full')}
    variants['hf_bf16']=torch.load(root/'oracle-bf16-direct/bf16.pt',weights_only=True)
    report={'variants':{},'components':{},'first_divergence':{},'layer_diffs':{}}
    for name,data in variants.items():
        percase={key:rows(value,ref[key],cases[key]['targets']) for key,value in data.items()}
        allrows=[r for key,v in percase.items() for r in v[1:]]
        report['variants'][name]={'cases':percase,'summary':{
            'positions':len(allrows),'mean_nrmse':statistics.mean(r['nrmse'] for r in allrows),
            'max_nrmse':max(r['nrmse'] for r in allrows),'mean_kl':statistics.mean(r['kl'] for r in allrows),
            'argmax_agreement':sum(r['argmax']==r['ref_argmax'] for r in allrows)/len(allrows),
            'target_nll_mean':statistics.mean(r['target_nll'] for r in allrows if 'target_nll' in r)}}
        unique={}
        for key,rs in percase.items():
            case=cases[key]
            for i,r in enumerate(rs[1:],1):
                unique[tuple(case['tokens'][:case['start']+i+1])]=r
        report['variants'][name]['unique_decode_summary']={
            'positions':len(unique),'mean_nrmse':statistics.mean(r['nrmse'] for r in unique.values()),
            'max_nrmse':max(r['nrmse'] for r in unique.values()),
            'mean_kl':statistics.mean(r['kl'] for r in unique.values()),
            'argmax_matches':sum(r['argmax']==r['ref_argmax'] for r in unique.values()),
            'mismatch_ref_margins':[r['ref_margin'] for r in unique.values() if r['argmax']!=r['ref_argmax']]}
    old=variants['legacy'];new=variants['full']
    report['isolated_differences']={name:{case:{'maxabs':float((tensor-old[case]).abs().max()),
        'different':int((tensor!=old[case]).sum()),'argmax_differences':int((tensor.argmax(-1)!=old[case].argmax(-1)).sum())}
        for case,tensor in data.items()} for name,data in variants.items() if name not in ('legacy','hf_bf16')}
    for case in ('baseline-load','candidate-load'):
        indices=(old[case].argmax(-1)!=new[case].argmax(-1)).nonzero().flatten().tolist()
        report['first_divergence'][case]={'indices':indices,'positions':[cases[case]['start']+i for i in indices],
            'at_generated_26':{n:report['variants'][n]['cases'][case][25] for n in variants}}
    raw=[]
    for rank in range(4):
        c=json.loads((root/f'audit/components-rank{rank}.json').read_text());raw+=c['layers']
        report['components'][f'communication_rank{rank}']=c['communication']
        a=torch.load(root/f'audit/layers-legacy-rank{rank}.pt',weights_only=True)
        b=torch.load(root/f'audit/layers-full-rank{rank}.pt',weights_only=True)
        report['layer_diffs'][rank]=[{ 'layer':i,'maxabs':float((a[i]-b[i]).abs().max()),
            'nrmse':float((a[i]-b[i]).square().mean().sqrt()/a[i].square().mean().sqrt())} for i in a]
    for key in ('q_old','q_new','k_old','k_new','v_new','attention_old','attention_new'):
        report['components'][key]={'mean_nrmse':statistics.mean(r[key]['nrmse'] for r in raw),
            'max_nrmse':max(r[key]['nrmse'] for r in raw),'maxabs':max(r[key]['maxabs'] for r in raw),
            'different':sum(r[key]['different'] for r in raw),'count':sum(r[key]['count'] for r in raw)}
    (root/'analysis.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'variants':{k:v['unique_decode_summary'] for k,v in report['variants'].items()},'components':report['components'],
                     'isolated':report['isolated_differences'],'divergence':report['first_divergence']['baseline-load']},indent=2))


if __name__=='__main__':main()
