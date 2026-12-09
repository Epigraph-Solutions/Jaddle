"""Graph automorphisms for symmetry detection, their generators returned
sparse: as the vertices each moves and their images.

Two backends:

* **dejavu** (``jaddle._dejavu``, built from ``csrc/`` and shipped in the
  wheels), loaded with ctypes: it hands each generator over as it finds it,
  with the vertices it moves, so memory stays about the graph's size. On an
  85,000-vertex graph with 2,020 generators it took 26 MB and 0.04 s.
* **bliss through igraph** (``pip install jaddle[symmetry]``), the fallback
  where the extension is missing. igraph returns every generator as a Python
  list of one int per vertex (about 40 bytes an entry): 8 GB and 5 s on the
  same graph. ``igraph_generators_capped`` runs it in a child Python with a
  memory cap, so a run that would need more dies there, not in the solver.

Kept free of JAX and the rest of Jaddle, so the child starts quickly.
"""

import ctypes
import functools
import importlib.machinery
import os

import numpy as np


@functools.lru_cache(maxsize=1)
def _dejavu():
    """The ``jaddle._dejavu`` library (ctypes), or ``None`` if it was not
    built."""
    here = os.path.dirname(os.path.abspath(__file__))
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        path = os.path.join(here, "_dejavu" + suffix)
        if os.path.exists(path):
            break
    else:
        return None
    try:
        lib = ctypes.CDLL(path)
    except OSError:
        return None
    p = ctypes.c_void_p
    lib.jaddle_dejavu_run.restype = p
    lib.jaddle_dejavu_run.argtypes = [
        ctypes.c_int, ctypes.c_int, p, p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p, ctypes.c_int,
    ]
    lib.jaddle_dejavu_fetch.restype = None
    lib.jaddle_dejavu_fetch.argtypes = [p, p, p, p, p, ctypes.POINTER(ctypes.c_int)]
    lib.jaddle_dejavu_free.restype = None
    lib.jaddle_dejavu_free.argtypes = [p]
    return lib


def dejavu_available():
    """Whether the bundled dejavu (``jaddle._dejavu``) can be used."""
    return _dejavu() is not None


def dejavu_generators(vertices, edges, colours, seed=0):
    """The automorphism group's generators of the graph (``edges`` an
    ``E × 2`` array, ``colours`` one int per vertex) by dejavu, as
    ``(moved, image)`` pairs: the vertices each moves, ascending, and where
    they go. Returns ``(generators, info)``, ``info`` with the group's order
    (``"group_order_log10"``) and whether the search ended
    deterministically (``"deterministic"``: otherwise a generator may be
    missing, with probability below 0.1%, which only leaves symmetry
    unbroken). Raises ``RuntimeError`` if dejavu fails."""
    lib = _dejavu()
    if lib is None:
        raise RuntimeError("jaddle._dejavu was not built")
    edges = np.ascontiguousarray(np.asarray(edges).reshape(-1, 2), np.int32)
    colours = np.ascontiguousarray(colours, np.int32)
    count, total = ctypes.c_int64(), ctypes.c_int64()
    error = ctypes.create_string_buffer(512)
    handle = lib.jaddle_dejavu_run(
        int(vertices), int(edges.shape[0]), colours.ctypes.data, edges.ctypes.data,
        int(seed), ctypes.byref(count), ctypes.byref(total), error, len(error),
    )
    if not handle:
        raise RuntimeError(f"dejavu failed: {error.value.decode(errors='replace')}")
    try:
        ptr = np.empty(count.value + 1, np.int64)
        moved = np.empty(total.value, np.int32)
        image = np.empty(total.value, np.int32)
        group = np.empty(2, np.float64)
        deterministic = ctypes.c_int()
        lib.jaddle_dejavu_fetch(
            handle, ptr.ctypes.data, moved.ctypes.data, image.ctypes.data,
            group.ctypes.data, ctypes.byref(deterministic),
        )
    finally:
        lib.jaddle_dejavu_free(handle)
    out = []
    for k in range(count.value):
        m = moved[ptr[k] : ptr[k + 1]].astype(np.int64)
        i = image[ptr[k] : ptr[k + 1]].astype(np.int64)
        order = np.argsort(m)
        out.append((m[order], i[order]))
    mantissa, exponent = float(group[0]), float(group[1])
    info = {
        "group_order_log10": exponent + (np.log10(mantissa) if mantissa > 0 else 0.0),
        "deterministic": bool(deterministic.value),
    }
    return out, info


def igraph_generators(vertices, edges, colours):
    """The automorphism group's generators of the graph (``edges`` an
    ``E × 2`` array, ``colours`` one int per vertex) as ``(moved, image)``
    pairs: the vertices each moves, ascending, and where they go. Converts
    and drops igraph's lists one at a time."""
    import igraph

    graph = igraph.Graph(n=int(vertices), edges=np.asarray(edges, np.int64).tolist())
    found = graph.automorphism_group(color=np.asarray(colours, np.int64).tolist())
    del graph
    out = []
    ident = None
    while found:
        perm = np.asarray(found.pop(), np.int64)
        if ident is None:
            ident = np.arange(perm.size)
        moved = np.flatnonzero(perm != ident)
        if moved.size:
            out.append((moved, perm[moved]))
    out.reverse()
    return out


def _main():
    """The child: reads ``(limit, vertices, edges, colours)`` pickled on
    stdin, writes ``(status, payload)`` pickled on stdout."""
    import pickle
    import sys

    limit, vertices, edges, colours = pickle.load(sys.stdin.buffer)
    try:
        if limit:
            import resource

            resource.setrlimit(resource.RLIMIT_AS, (int(limit), int(limit)))
        result = ("ok", igraph_generators(vertices, edges, colours))
    except MemoryError:
        result = ("memory", None)
    except BaseException as error:  # noqa: BLE001 - reported to the parent
        result = ("error", repr(error))
    pickle.dump(result, sys.stdout.buffer, protocol=pickle.HIGHEST_PROTOCOL)
    sys.stdout.buffer.flush()


def igraph_generators_capped(vertices, edges, colours, limit):
    """``igraph_generators`` in a child Python (``python -m
    jaddle._bliss``, so the caller's script is not run again there, as
    multiprocessing's spawn would) whose address space is capped at
    ``limit`` bytes (no cap where ``resource`` is missing). Returns
    ``(generators, None)``, or ``(None, reason)`` when the child ran out of
    memory or died."""
    import pickle
    import subprocess
    import sys

    process = subprocess.Popen(
        [sys.executable, "-m", "jaddle._bliss"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    request = pickle.dumps(
        (limit, int(vertices), np.asarray(edges, np.int64), np.asarray(colours, np.int64)),
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    try:
        out, _ = process.communicate(request)
        status, payload = pickle.loads(out)
    except (EOFError, pickle.UnpicklingError, BrokenPipeError, ValueError):
        status, payload = "died", None
    if status == "ok":
        return payload, None
    if status in ("memory", "died"):
        cap = "the memory available" if not limit else f"{limit / 1e9:.1f} GB"
        return None, f"bliss needed more than {cap}"
    return None, f"bliss failed: {payload}"


if __name__ == "__main__":
    _main()
