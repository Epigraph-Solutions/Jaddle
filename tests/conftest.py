"""Shared test setup.

Tests run on CPU in double precision by default: small problems are faster on
CPU than on a GPU (no transfer or launch overhead), results are deterministic,
and CI runners have no GPU. Set JAX_PLATFORMS before running pytest to override.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

# The learned libraries are on by default (``solve(lns_library=True,
# cut_library=True)``): tests read and write their own files, never the
# user's ~/.jaddle.
import tempfile  # noqa: E402

_LIBRARIES = tempfile.mkdtemp(prefix="jaddle-test-libraries-")
os.environ.setdefault("JADDLE_LNS_LIBRARY", os.path.join(_LIBRARIES, "lns_library.json"))
os.environ.setdefault("JADDLE_CUT_LIBRARY", os.path.join(_LIBRARIES, "cut_library.json"))
os.environ.setdefault(
    "JADDLE_NODE_POLICY_LIBRARY", os.path.join(_LIBRARIES, "node_policy_library.json")
)

import jaddle.jaddle_optimisers as jo  # noqa: E402

jo.configure_jax("float64")
