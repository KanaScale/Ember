"""A saved slot layout replaces two qualification calls but never the live plan."""
from types import SimpleNamespace as Obj
from unittest.mock import Mock, call

import pytest
import torch

from ember.graphs.prefill_graphs import PrefillGraphs


def slot(rows):
    owner = object.__new__(PrefillGraphs)
    owner.prefill = Obj(cache=Obj(key=Obj(dtype=torch.bfloat16)))
    owner.plan = Mock()
    owner.seed = Mock(return_value=('long', 'long_tables'))
    wrapper = Obj(_backend='fa2' if rows <= 64 else 'fa3', _plan_info=[0, 64, 1024])
    entry = Obj(name='slot', shape=(rows, 1), attention=Obj(wrapper=wrapper),
                chunks='short', tables='short_tables')
    return owner, entry


@pytest.mark.parametrize('rows', [16, 128])
def test_saved_layout_still_binds_real_short_plan(rows):
    owner, e = slot(rows)
    owner._bind_slot(e, {'slot': [0, 64, 1024]})
    owner.plan.assert_called_once_with(e, e.chunks, e.tables)
    owner.seed.assert_not_called()
    for bad in ({}, {'slot': [0, 128, 1024]}):
        with pytest.raises(ValueError, match='differs from SAVE'):
            owner._bind_slot(e, bad)
    e.attention.wrapper._backend = 'other'
    with pytest.raises(ValueError, match='backend'):
        owner._bind_slot(e, {'slot': [0, 64, 1024]})


def test_save_still_qualifies_long_context_and_restores_short_seed():
    owner, e = slot(128)
    owner._bind_slot(e, None)
    assert owner.plan.call_args_list == [call(e,'short','short_tables'), call(e,'long','long_tables'),
                                         call(e,'short','short_tables')]
    def changed(entry, chunks, tables):
        if chunks == 'long':
            entry.attention.wrapper._plan_info[2] += 1
    owner.plan.side_effect = changed
    with pytest.raises(ValueError, match='changed captured'):
        owner._bind_slot(e, None)
