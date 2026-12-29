# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

import warnings


def warn_moved_extension(module: str, *, has_extra: bool = False) -> None:
    """Warn at the caller's import of a bundled extension moving to ag2_extensions."""
    name = module.rsplit(".", 1)[-1]
    package = f"ag2-extensions[{name}]" if has_extra else "ag2-extensions"
    warnings.warn(
        f"{module} is deprecated and will be removed in 1.6.0. "
        f'The replacement is ag2_extensions.{name} in "{package}". '
        "See https://github.com/ag2ai/ag2-extensions for availability and installation.",
        DeprecationWarning,
        stacklevel=3,
    )
