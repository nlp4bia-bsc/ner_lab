"""Selection's task table, strings only so importing it never loads its dependencies."""

from __future__ import annotations

TASKS: dict[str, tuple[str, str]] = {
    "encode_documents": ("lab.selection.encode", "encode_documents"),
    "select_documents": ("lab.selection.select", "select_documents"),
}

REQUIRES = ("torch", "sklearn")
