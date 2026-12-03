"""Persistent opt-in repository search."""

from .client import index_repo, search_code, search_imports

__all__ = ["index_repo", "search_code", "search_imports"]
