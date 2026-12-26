"""Runs Metal kernels on the CPU so their arithmetic can be tested without a Mac.

The kernel source is compiled as C++ against a few small vector types.  This
checks the arithmetic and the argument order, not the Metal compiler and not
GPU timing; ``clear_air_ops.verify`` repeats the comparison on the real GPU.
"""
import ctypes
import hashlib
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

SHIM = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#define kernel static
#define device
#define constant const
typedef unsigned char uchar;
typedef unsigned int uint;
typedef _Float16 half;
struct uint2 { uint x, y; }; struct uint3 { uint x, y, z; };
template <int N> struct vec;
template <> struct vec<2> { float x, y; vec() {} explicit vec(float a) : x(a), y(a) {} vec(float a, float b) : x(a), y(b) {}
  float &operator[](int i) { return (&x)[i]; } float operator[](int i) const { return (&x)[i]; } };
template <> struct vec<3> { float x, y, z; vec() {} explicit vec(float a) : x(a), y(a), z(a) {}
  vec(float a, float b, float c) : x(a), y(b), z(c) {}
  float &operator[](int i) { return (&x)[i]; } float operator[](int i) const { return (&x)[i]; } };
typedef vec<2> float2; typedef vec<3> float3;
#define OP(o) \
  template <int N> vec<N> operator o(vec<N> a, vec<N> b) { vec<N> r; for (int i = 0; i < N; ++i) r[i] = a[i] o b[i]; return r; } \
  template <int N> vec<N> operator o(vec<N> a, float b) { vec<N> r; for (int i = 0; i < N; ++i) r[i] = a[i] o b; return r; } \
  template <int N> vec<N> operator o(float a, vec<N> b) { vec<N> r; for (int i = 0; i < N; ++i) r[i] = a o b[i]; return r; }
OP(+) OP(-) OP(*) OP(/)
template <int N> float dot(vec<N> a, vec<N> b) { float s = 0; for (int i = 0; i < N; ++i) s += a[i] * b[i]; return s; }
template <int N> vec<N> max(vec<N> a, vec<N> b) { vec<N> r; for (int i = 0; i < N; ++i) r[i] = std::max(a[i], b[i]); return r; }
template <int N> vec<N> min(vec<N> a, vec<N> b) { vec<N> r; for (int i = 0; i < N; ++i) r[i] = std::min(a[i], b[i]); return r; }
template <int N> vec<N> clamp(vec<N> v, vec<N> a, vec<N> b) { return min(max(v, a), b); }
inline float max(float a, float b) { return std::max(a, b); }
inline float min(float a, float b) { return std::min(a, b); }
inline uint min(uint a, uint b) { return std::min(a, b); }
inline float clamp(float v, float a, float b) { return std::min(std::max(v, a), b); }
inline int clamp(int v, int a, int b) { return std::min(std::max(v, a), b); }
using std::floor; using std::pow; using std::exp; using std::sqrt; using std::exp2; using std::tanh; using std::abs;
"""


class HostLibrary:
    """Stands in for the object ``torch.mps.compile_shader`` returns."""

    def __init__(self, source):
        compiler = shutil.which('g++') or shutil.which('clang++')
        if compiler is None:
            raise RuntimeError('no C++ compiler')
        body = source.replace('#include <metal_stdlib>', '').replace('using namespace metal;', '')
        body = re.sub(r'\[\[[^\]]*\]\]', '', body)
        wrap = ''
        for name, args in re.findall(r'kernel void (\w+)\((.*?)\)\s*\{', body, re.S):
            args = [' '.join(a.split()) for a in args.split(',')]
            place = {'uint': 'i', 'uint2': 'uint2{i % nx, i / nx}', 'uint3': 'uint3{i % nx, i / nx % ny, i / nx / ny}'}[args.pop().split()[0]]
            passed, taken = [], []
            for k, a in enumerate(args):
                kind = re.match(r'(?:device|constant) (?:const )?(\w+) ([*&])', a)
                taken.append('%s *a%d' % (kind[1], k))
                passed.append(('*' if kind[2] == '&' else '') + 'a%d' % k)
            wrap += ('extern "C" void run_%s(%s, uint n, uint nx, uint ny) {\n#pragma omp parallel for\n'
                     'for (uint i = 0; i < n; ++i) %s(%s, %s); }\n' % (name, ', '.join(taken), name, ', '.join(passed), place))
        text = SHIM + body + wrap
        folder = Path(tempfile.gettempdir()) / 'clear_air_host_kernels'
        folder.mkdir(exist_ok=True)
        stem = folder / hashlib.sha256((compiler + text).encode()).hexdigest()[:20]
        if not stem.with_suffix('.so').exists():
            stem.with_suffix('.cpp').write_text(text)
            build = [compiler, '-std=c++17', '-O3', '-shared', '-fPIC', '-w', str(stem.with_suffix('.cpp')), '-o',
                     str(stem.with_suffix('.so'))]
            done = subprocess.run(build[:2] + ['-fopenmp'] + build[2:], capture_output=True, text=True)
            if done.returncode:
                done = subprocess.run(build, capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError('kernels do not compile:\n' + done.stderr[:3000])
        self.lib = ctypes.CDLL(str(stem.with_suffix('.so')))

    def __getattr__(self, name):
        run = getattr(self.lib, 'run_' + name)

        def call(*args, threads):
            keep, out = [], []
            for a in args:
                if isinstance(a, torch.Tensor):
                    if not a.is_contiguous():
                        raise ValueError('kernel arguments must be contiguous')
                    out.append(ctypes.c_void_p(a.data_ptr()))
                elif isinstance(a, (list, tuple)):          # as torch does: numbers inside the command, 4 KB at most
                    if len(a) > 1024 or not all(isinstance(v, float) for v in a):
                        raise ValueError('kernel lists are up to 1024 floats')
                    keep.append((ctypes.c_float * len(a))(*a))
                    out.append(ctypes.byref(keep[-1]))
                else:
                    keep.append(ctypes.c_uint(a) if isinstance(a, int) else ctypes.c_float(a))
                    out.append(ctypes.byref(keep[-1]))
            grid = (threads,) if isinstance(threads, int) else tuple(threads)
            run(*out, *(ctypes.c_uint(v) for v in (math.prod(grid), grid[0], grid[1] if len(grid) > 1 else 1)))
        return call
