"""Isolated CPU module overlay; preserve the server Ember package as fallback."""
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
