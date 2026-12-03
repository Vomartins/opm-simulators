/*
  Copyright Equinor ASA 2026

  This file is part of the Open Porous Media project (OPM).

  OPM is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  OPM is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with OPM.  If not, see <http://www.gnu.org/licenses/>.
*/
#include <config.h>

#include <opm/simulators/linalg/gpuistl/detail/wellCyclicReduction.hpp>

#include <cuda_runtime.h>

namespace Opm::gpuistl::detail
{

namespace
{
    constexpr int bs = wellCrBlockSize;
    constexpr int threadsPerChain = 256;

    // y -= M x
    template <typename T>
    __device__ void blockMmv(const T* M, const T* x, T* y)
    {
        for (int i = 0; i < bs; ++i) {
            T s = 0;
            for (int j = 0; j < bs; ++j) {
                s += M[i * bs + j] * x[j];
            }
            y[i] -= s;
        }
    }

    // One workgroup per chain.  The chain's right-hand side is gathered into a
    // work vector in chain order, reduced level by level and solved back in
    // place, then scattered to sol.  At each level the threads write only rows
    // that no other thread of the level reads, so a barrier per level suffices.
    template <typename T>
    __global__ void wellCyclicReductionKernel(const WellCyclicReductionView<T> v,
                                              const T* rhs,
                                              T* sol,
                                              bool useShared)
    {
        extern __shared__ unsigned char sharedBytes[];
        const int chain = blockIdx.x;
        const int start = v.chainStart[chain];
        const int n = v.chainStart[chain + 1] - start;
        T* w = useShared ? reinterpret_cast<T*>(sharedBytes) : v.scratch + start * bs;

        for (int k = threadIdx.x; k < n * bs; k += blockDim.x) {
            w[k] = rhs[v.rows[start + k / bs] * bs + k % bs];
        }
        __syncthreads();

        const int lo = v.levelStart[chain];
        const int numLevels = v.numLevels[chain];
        for (int level = 0; level < numLevels; ++level) {
            const int end = v.fwdBegin[lo + level + 1];
            for (int e = v.fwdBegin[lo + level] + threadIdx.x; e < end; e += blockDim.x) {
                T* r = w + v.fwdPos[e] * bs;
                T y[bs];
                for (int i = 0; i < bs; ++i) {
                    y[i] = r[i];
                }
                if (v.fwdLeft[e] >= 0) {
                    blockMmv(v.fwdAlpha + e * bs * bs, w + v.fwdLeft[e] * bs, y);
                }
                if (v.fwdRight[e] >= 0) {
                    blockMmv(v.fwdGamma + e * bs * bs, w + v.fwdRight[e] * bs, y);
                }
                for (int i = 0; i < bs; ++i) {
                    r[i] = y[i];
                }
            }
            __syncthreads();
        }

        for (int level = numLevels; level >= 0; --level) {
            const int end = v.bwdBegin[lo + level + 1];
            for (int e = v.bwdBegin[lo + level] + threadIdx.x; e < end; e += blockDim.x) {
                T* r = w + v.bwdPos[e] * bs;
                const T* inv = v.bwdInv + e * bs * bs;
                T x[bs];
                for (int i = 0; i < bs; ++i) {
                    T s = 0;
                    for (int j = 0; j < bs; ++j) {
                        s += inv[i * bs + j] * r[j];
                    }
                    x[i] = s;
                }
                if (v.bwdLeft[e] >= 0) {
                    blockMmv(v.bwdLeftM + e * bs * bs, w + v.bwdLeft[e] * bs, x);
                }
                if (v.bwdRight[e] >= 0) {
                    blockMmv(v.bwdRightM + e * bs * bs, w + v.bwdRight[e] * bs, x);
                }
                for (int i = 0; i < bs; ++i) {
                    r[i] = x[i];
                }
            }
            __syncthreads();
        }

        for (int k = threadIdx.x; k < n * bs; k += blockDim.x) {
            sol[v.rows[start + k / bs] * bs + k % bs] = w[k];
        }
    }
} // anonymous namespace

template <typename T>
void
solveWellCyclicReduction(const WellCyclicReductionView<T>& view, const T* rhs, T* sol)
{
    if (view.numChains == 0) {
        return;
    }
    const bool useShared = view.scratch == nullptr;
    const std::size_t sharedBytes = useShared ? view.maxChainLength * bs * sizeof(T) : 0;
    wellCyclicReductionKernel<T><<<view.numChains, threadsPerChain, sharedBytes>>>(view, rhs, sol, useShared);
}

template void solveWellCyclicReduction<double>(const WellCyclicReductionView<double>&, const double*, double*);
template void solveWellCyclicReduction<float>(const WellCyclicReductionView<float>&, const float*, float*);

} // namespace Opm::gpuistl::detail
