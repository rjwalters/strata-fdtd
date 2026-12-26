"""Pytest configuration for strata-fdtd test suite.

This conftest.py handles critical initialization that must occur before
any test imports, including OpenMP conflict resolution.
"""

import os
import sys
from pathlib import Path

# Ensure tests run against this checkout's src/strata_fdtd even when executed
# using a shared scikit-build-core editable .venv from another git worktree.
_LOCAL_PKG_DIR = Path(__file__).resolve().parents[1] / "src" / "strata_fdtd"
if _LOCAL_PKG_DIR.is_dir():
    for _finder in sys.meta_path:
        _known = getattr(_finder, "known_source_files", None)
        if isinstance(_known, dict) and "strata_fdtd" in _known:
            _old_pkg_dir = str(Path(_known["strata_fdtd"]).resolve().parent)
            _new_pkg_dir = str(_LOCAL_PKG_DIR)
            if _old_pkg_dir != _new_pkg_dir:
                _finder.known_source_files = {
                    k: (
                        _new_pkg_dir + v[len(_old_pkg_dir) :]
                        if v.startswith(_old_pkg_dir)
                        and Path(_new_pkg_dir + v[len(_old_pkg_dir) :]).exists()
                        else v
                    )
                    for k, v in _known.items()
                }

# =============================================================================
# OpenMP Library Conflict Resolution (Issue #10)
# =============================================================================
# Both PyTorch and our native C++ FDTD kernels link against OpenMP. When both
# are imported in the same Python process, multiple OpenMP runtimes are
# initialized, causing the error:
#
#   OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already
#   initialized.
#
# Setting KMP_DUPLICATE_LIB_OK=TRUE allows multiple OpenMP runtimes to coexist.
# This is safe in test environments where:
#   1. We're not relying on OpenMP for numerical accuracy across libraries
#   2. Tests run in isolated processes anyway
#   3. Performance isn't critical during testing
#
# This MUST be set before importing torch or the native extension.
# =============================================================================
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def pytest_configure(config):
    """Called after command line options have been parsed and all plugins
    and initial conftest files been loaded.
    """
    # Ensure the environment variable is set even if conftest imports happen
    # after os.environ is already read by some libraries
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
