"""Builds jaddle._dejavu, the dejavu symmetry library (csrc/), for the
stable ABI. Everything else is in pyproject.toml. The extension is optional:
where it cannot be compiled, Jaddle installs without it and symmetry
detection falls back to igraph (``pip install jaddle[symmetry]``)."""

import sys

from setuptools import Extension, setup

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
    options={"bdist_wheel": {"py_limited_api": "cp311"}},
)
