import json
import pytest
import torch

from ember.weights.minicpm3 import convert
from tests.test_minicpm3 import config


def test_minicpm_conversion(tmp_path):
    (tmp_path/'config.json').write_text(json.dumps(config()))
    path = tmp_path/'pytorch_model.bin'
    w = torch.randn(64,32)
    torch.save({'model.embed_tokens.weight':w,'lm_head.weight':w},path)
    result = convert(path)
    assert result['tensors']==1
    assert convert(path,verify=True,expected_sha256=result['source_sha256'])==result
    with pytest.raises(FileExistsError):
        convert(path)
    with pytest.raises(ValueError,match='SHA-256'):
        convert(path,verify=True,expected_sha256='invalid')
    torch.save({'model.embed_tokens.weight':w,'lm_head.weight':w+1},path)
    with pytest.raises(ValueError,match='different tied'):
        convert(path,verify=True)
