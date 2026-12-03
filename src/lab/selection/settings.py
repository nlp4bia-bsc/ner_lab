"""Checking a selector's or representation's own settings against its signature."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any


def own_settings(function: Callable[..., Any]) -> dict[str, inspect.Parameter]:
    """The keyword-only parameters a function takes besides `random_state`, by name."""
    parameters = inspect.signature(function).parameters.values()

    return {
        parameter.name: parameter
        for parameter in parameters
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.name != "random_state"
    }


def check_settings(
    function: Callable[..., Any], settings: Mapping[str, Any], name: str, argument: str
) -> None:
    """
    Raise when `settings` holds a key `function` does not take, or lacks one it requires.

    `name` is the selector or representation and `argument` the keyword the settings
    came in, so the message says where to fix them.
    """
    allowed = own_settings(function)
    unknown = sorted(set(settings) - set(allowed))

    if unknown:
        raise ValueError(
            f"{argument} for {name!r} has unknown settings {unknown[:10]}; "
            f"{name!r} takes {sorted(allowed) or 'none'}."
        )

    required = [
        setting
        for setting, parameter in allowed.items()
        if parameter.default is inspect.Parameter.empty and setting not in settings
    ]

    if required:
        raise ValueError(f"{name!r} needs {required} in {argument}.")
