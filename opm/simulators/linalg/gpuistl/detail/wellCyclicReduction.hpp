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
#ifndef OPM_GPUISTL_WELL_CYCLIC_REDUCTION_HPP
#define OPM_GPUISTL_WELL_CYCLIC_REDUCTION_HPP

#include <cstddef>

namespace Opm::gpuistl::detail
{

// Block size of the well equations.
inline constexpr int wellCrBlockSize = 4;

// Device arrays of a block cyclic reduction factorization, one chain per
// workgroup; see GpuWellCyclicReduction for the layout.  Blocks are row-major,
// wellCrBlockSize^2 entries each.
template <typename T>
struct WellCyclicReductionView {
    int numChains = 0;
    const int* chainStart = nullptr; // [numChains + 1], into rows
    const int* rows = nullptr; // block row in D of each chain position
    const int* levelStart = nullptr; // per chain, first slot in the begin arrays
    const int* numLevels = nullptr; // [numChains]
    // Forward reduction, levels 0 .. numLevels-1:
    //   r[pos] -= alpha * r[left] + gamma * r[right]
    const int* fwdBegin = nullptr;
    const int* fwdPos = nullptr;
    const int* fwdLeft = nullptr; // -1 if none
    const int* fwdRight = nullptr; // -1 if none
    const T* fwdAlpha = nullptr;
    const T* fwdGamma = nullptr;
    // Back substitution, levels numLevels .. 0:
    //   r[pos] = inv * r[pos] - leftM * r[left] - rightM * r[right]
    const int* bwdBegin = nullptr;
    const int* bwdPos = nullptr;
    const int* bwdLeft = nullptr;
    const int* bwdRight = nullptr;
    const T* bwdInv = nullptr;
    const T* bwdLeftM = nullptr;
    const T* bwdRightM = nullptr;
    // Work space for chains too long for shared memory, one entry per
    // scalar of D; null if every chain fits.
    T* scratch = nullptr;
    int maxChainLength = 0;
};

// sol = D^{-1} rhs.  rhs and sol have D.N() * wellCrBlockSize entries and
// must not overlap.
template <typename T>
void solveWellCyclicReduction(const WellCyclicReductionView<T>& view, const T* rhs, T* sol);

// Largest chain length, in blocks, whose work vector goes in shared memory.
template <typename T>
constexpr int wellCrMaxSharedChain()
{
    return static_cast<int>(32768 / (wellCrBlockSize * sizeof(T)));
}

} // namespace Opm::gpuistl::detail

#endif // OPM_GPUISTL_WELL_CYCLIC_REDUCTION_HPP
