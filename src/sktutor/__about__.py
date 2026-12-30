# -*- coding: utf-8 -*-
from importlib.metadata import version

__all__ = [
    "__title__", "__summary__", "__uri__", "__version__", "__author__",
    "__email__", "__license__", "__copyright__",
]


__title__ = "sktutor"
__summary__ = "sktutor helps your machines learn."
__uri__ = "https://github.com/dfd/sktutor"

# the version is set in pyproject.toml
__version__ = version(__title__)

__author__ = "Dave Decker"
__email__ = "dave.decker@gmail.com"

__license__ = "BSD license"
__copyright__ = "Copyright 2017 {0}".format(__author__)
