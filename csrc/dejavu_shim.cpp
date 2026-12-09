// jaddle._dejavu: dejavu (csrc/dejavu, Markus Anders, MIT) behind a small C
// interface that jaddle/_bliss.py loads with ctypes. Each generator is kept
// sparse, as the vertices it moves and their images, so memory stays about
// the size of the graph however many generators come back (igraph returns
// each as a list of one int per vertex: 8 GB on an 85,000-vertex graph with
// 2,020 generators, against 26 MB here).
//
// No Python API is used beyond a stub module, so the library is built once
// for the stable ABI and a single wheel serves every Python version.
#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030B0000
#endif
#include <Python.h>

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <exception>
#include <vector>

#include "dejavu.h"

#if defined(_WIN32)
#define JADDLE_EXPORT extern "C" __declspec(dllexport)
#else
#define JADDLE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
struct result {
    std::vector<int64_t> ptr{0};
    std::vector<int32_t> moved, image;
    double group_mantissa = 1.0;
    int group_exponent = 0;
    int deterministic = 0;
};
}  // namespace

// The automorphism group's generators of the graph with ``nv`` vertices
// coloured ``colours`` and the ``ne`` undirected edges ``edges`` (pairs,
// endpoints distinct). Returns a handle for jaddle_dejavu_fetch and
// jaddle_dejavu_free, or null on an error (``error`` gets its message).
JADDLE_EXPORT void* jaddle_dejavu_run(int nv, int ne, const int32_t* colours,
                                      const int32_t* edges, int seed,
                                      int64_t* generators, int64_t* entries,
                                      char* error, int error_size) {
    try {
        std::vector<int> degree(nv, 0);
        for (int e = 0; e < ne; ++e) {
            ++degree[edges[2 * e]];
            ++degree[edges[2 * e + 1]];
        }
        dejavu::static_graph graph;
        graph.initialize_graph(nv, ne);
        for (int v = 0; v < nv; ++v) graph.add_vertex(colours[v], degree[v]);
        for (int e = 0; e < ne; ++e) {
            int a = edges[2 * e], b = edges[2 * e + 1];
            if (a > b) std::swap(a, b);
            graph.add_edge(a, b);
        }
        result* out = new result();
        dejavu_hook hook = [out](int, const int* p, int support, const int* moved) {
            for (int k = 0; k < support; ++k) {
                out->moved.push_back(moved[k]);
                out->image.push_back(p[moved[k]]);
            }
            out->ptr.push_back(static_cast<int64_t>(out->moved.size()));
        };
        dejavu::solver solver;
        solver.set_print(false);
        solver.set_seed(seed);
        solver.automorphisms(&graph, hook);
        out->group_mantissa = solver.get_automorphism_group_size().mantissa;
        out->group_exponent = solver.get_automorphism_group_size().exponent;
        out->deterministic = solver.get_deterministic_termination();
        *generators = static_cast<int64_t>(out->ptr.size()) - 1;
        *entries = static_cast<int64_t>(out->moved.size());
        return out;
    } catch (const std::exception& e) {
        if (error && error_size > 0) {
            std::snprintf(error, error_size, "%s", e.what());
        }
        return nullptr;
    }
}

// Copies the generators out: ``ptr`` (generators + 1 offsets), ``moved`` and
// ``image`` (entries each); ``group`` gets the group order's mantissa and
// base-10 exponent.
JADDLE_EXPORT void jaddle_dejavu_fetch(void* handle, int64_t* ptr, int32_t* moved,
                                       int32_t* image, double* group,
                                       int* deterministic) {
    const result* r = static_cast<const result*>(handle);
    std::copy(r->ptr.begin(), r->ptr.end(), ptr);
    std::copy(r->moved.begin(), r->moved.end(), moved);
    std::copy(r->image.begin(), r->image.end(), image);
    group[0] = r->group_mantissa;
    group[1] = r->group_exponent;
    *deterministic = r->deterministic;
}

JADDLE_EXPORT void jaddle_dejavu_free(void* handle) {
    delete static_cast<result*>(handle);
}

// A stub module, so the library is a valid extension; Jaddle loads it with
// ctypes, not import.
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_dejavu", nullptr, -1, nullptr};
PyMODINIT_FUNC PyInit__dejavu(void) { return PyModule_Create(&module); }
