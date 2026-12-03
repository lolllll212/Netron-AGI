"""Stable public repository search API; native acceleration is optional."""

from .. import _native


def index_repo(root, incremental=False):
    return _native.index_repo(root, incremental)


def search_code(query, root, mode="fts", limit=20):
    return _native.search_code(query, root, mode, limit)


def search_imports(module, root):
    return _native.search_imports(module, root)
