"""Check paired LOAD evidence and extract the physical workspace ownership audit."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args();root=args.root
    audit=json.loads((root/'audit-v2/summary.json').read_text())
    saved=json.loads((root/'model-v2/summary.json').read_text())
    rows={name:json.loads((root/name/'summary.json').read_text()) for name in ('off','on')}
    assert audit['passed'] and saved['passed'] and all(r['passed'] for r in rows.values())
    assert saved['graph_checks']==rows['on']['graph_checks']==rows['off']['graph_checks']
    before,after=rows['off'],rows['on']
    assert {k:v for k,v in after['configuration'].items() if k!='shared_blas_workspace'}==before['configuration']
    assert before['timing_scope']==after['timing_scope']
    for key in ('tokens','prefill_tokens','decode_tokens','execution','rpc_counts','decode_batch_histogram'):
        assert before['measurement'][key]==after['measurement'][key],key
    for r in rows.values():
        assert all(x['capture_calls']==x['cuda_capture_calls']==0 for x in r['rank_startup'])
    assert [r['host_cpu'] for r in before['rank_startup']]==[r['host_cpu'] for r in after['rank_startup']]
    assert [r['kv_residency'] for r in before['measurement']['kv']]==[r['kv_residency'] for r in after['measurement']['kv']]
    def signature(row):
        return [{k:v for k,v in x.items() if k not in ('start','end','seconds')} for x in row['measurement']['rpc_calls']]
    assert signature(before)==signature(after)
    commands={r['name']:r for r in json.loads((root/'validation-v2-commands.json').read_text())}
    assert all(r['exit_code']==0 for r in commands.values())
    result={'passed':True,'runs_per_case':1,'outputs_workload_kv_and_affinity_equal':True,'metrics':{},'cases':{}}
    for key in ('seconds','output_tokens_per_second','prefill_seconds','decode_seconds','other_seconds'):
        a,b=before['measurement'][key],after['measurement'][key]
        result['metrics'][key]={'off':a,'on':b,'change_percent':100*(b/a-1)}
    for name,row in rows.items():
        m=row['measurement']
        result['cases'][name]={'startup_seconds':commands[name]['startup_seconds'],
            'ready_memory_mib':row['ready_memory_mib'],'request_memory_mib':m['memory_mib'],
            'physical_kv_mib':[r['kv_residency']['resident_bytes']/2**20 for r in m['kv']],
            'torch_allocated_mib':[r['memory']['torch_allocated_bytes']/2**20 for r in m['kv']],
            'torch_reserved_mib':[r['memory']['torch_reserved_bytes']/2**20 for r in m['kv']]}
    result['audited_workspace_mib']={}
    for name,rows_ in [('off',audit['after_request']),('on',saved['after_request'])]:
        summary=[]
        for rank in rows_:
            last=rank['history'][-1]
            workers=[r for r in last['workspaces'] if r['stream']==last['worker_stream']]
            assert len(workers)==1
            row=workers[0]
            summary.append({'requested_mib':row['bytes']/2**20,
                'containing_segment_mib':row['segments'][0]['total_size']/2**20,
                'aliases_attention':row['address'] in last['attention_addresses'].values()})
        result['audited_workspace_mib'][name]=summary
    result['throughput_non_regressing']=after['measurement']['output_tokens_per_second']>=before['measurement']['output_tokens_per_second']
    (root/'comparison.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
