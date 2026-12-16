"""Builds Jaddle's compiled extensions, both for the stable ABI; everything
else is in pyproject.toml.

- jaddle._native, the CPU kernels of the MIP search (rust/, with
  setuptools-rust). Without a Rust toolchain the build fails; set
  JADDLE_NO_NATIVE=1 to install without it, and the search falls back to
  its JAX and numpy kernels.
- jaddle._dejavu, the dejavu symmetry library (csrc/). It is optional:
  where it cannot be compiled, Jaddle installs without it and symmetry
  detection falls back to igraph (``pip install jaddle[symmetry]``)."""

import os
import sys

from setuptools import Extension, setup
from setuptools_rust import Binding, RustExtension

if sys.platform == "win32":
    args, link = ["/std:c++14", "/O2", "/EHsc"], []
else:
    args = ["-std=c++14", "-O3", "-fvisibility=hidden"]
    link = ["-s"] if sys.platform.startswith("linux") else []

setup(
    ext_modules=[
        Extension(
            "jaddle._dejavu",
            sources=["csrc/dejavu_shim.cpp"],
            include_dirs=["csrc/dejavu"],
            language="c++",
            extra_compile_args=args,
            extra_link_args=link,
            define_macros=[("Py_LIMITED_API", "0x030B0000")],
            py_limited_api=True,
            optional=True,
        )
    ],
    rust_extensions=(
        []
        if os.environ.get("JADDLE_NO_NATIVE")
        else [
            RustExtension(
                "jaddle._native",
                path="rust/Cargo.toml",
                binding=Binding.PyO3,
                py_limited_api=True,
            )
        ]
    ),
    options={"bdist_wheel": {"py_limited_api": "cp311"}},
)
