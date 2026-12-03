"""Shared-owner checks within one explicit mutation-free preparation phase."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

_current = ContextVar('ember_owner_validation', default=None)


@contextmanager
def owner_validation_batch():
    if _current.get() is not None:
        yield
        return
    token = _current.set({})
    try:
        yield
    finally:
        _current.reset(token)


def shared_owner_check(function):
    @wraps(function)
    def checked(owner, scope=None):
        cache = _current.get()
        if cache is None:
            return function(owner, scope)
        effective_scope = owner.scope if scope is None else scope
        key = (function, id(owner), effective_scope)
        if key not in cache:
            result = function(owner, scope)
            if result is not None:
                raise ValueError('shared owner check returned a nonempty receipt')
            cache[key] = owner
        return None
    return checked


def prepared_descriptor(function):
    """Reuse a CPU descriptor result while its preparation phase forbids edits.

    Nothing survives the phase. This never validates a current GPU pointer or
    resource; callers still resolve current resources and bounds independently.
    """
    @wraps(function)
    def checked(value):
        cache = _current.get()
        if cache is None:
            return function(value)
        key = (function, id(value))
        if key not in cache:
            cache[key] = (value, function(value))
        return cache[key][1]
    return checked
