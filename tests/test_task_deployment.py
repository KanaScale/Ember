from unittest.mock import patch
import pytest
from ember import cli
from ember.execution.text_protocol import TextConfig


def test_hybrid_mtp_cli():
    argv=['--model','fixture','--task','hybrid','--task-device','cpu','--mtp','--prompt','hi']
    with patch('ember.distributed.text_worker.TextWorker') as cls:
        call = cls.return_value.submit_generation
        call.return_value.result.return_value = {}
        cli.main(argv)
        assert cls.call_args.args[0].capabilities()['mtp_depth']==1
        assert call.call_args.kwargs==dict(speculative_tokens=1)
        for extra in (['--tp-size','2'],['--image','x','--vision-cache-mib','1'],['--task','embed']):
            with pytest.raises(SystemExit):
                cli.main(argv+extra)
        assert cls.call_count==1


def test_early_archive_check():
    c = TextConfig('x','hybrid',mtp=True)
    saved = dict(task='hybrid',batch=4,context=256,dtype='bfloat16',mtp={'depth':1})
    c.check_archive(saved)
    for k,v in dict(mtp=None,task='embed',batch=1,context=8,dtype='float16').items():
        with pytest.raises(ValueError):
            c.check_archive(dict(saved,**{k:v}))
