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
#ifndef OPM_GPUSYSTEMBACKEND_HEADER_INCLUDED
#define OPM_GPUSYSTEMBACKEND_HEADER_INCLUDED

#include <opm/simulators/linalg/gpuistl/GpuSystemTypes.hpp>
#include <opm/simulators/linalg/gpuistl/GpuWellCyclicReduction.hpp>
#include <opm/simulators/linalg/gpuistl/detail/FlexibleSolverWrapper.hpp>
#include <opm/simulators/linalg/system/SystemPreconditioner.hpp>

#include <dune/common/parallel/communication.hh>
#include <dune/istl/ilu.hh>
#include <dune/istl/paamg/pinfo.hh>

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace Opm::gpuistl
{

// Backend traits for the GPU instantiation of SystemPreconditioner; see
// CpuSystemBackend for the CPU counterpart.
//
// The reservoir sub-solvers run on the GPU through FlexibleSolverWrapper.
// The well sub-solver runs on the GPU as well, either as a direct solve by
// block cyclic reduction (GpuWellCyclicReduction) or as an iterative solver on
// a block-sparse device copy of the well matrix D, unless it is umfpack, which
// runs on the CPU on the host copy of D.  Sequential runs only.
template <typename ScalarT>
struct GpuSystemBackend {
    static constexpr bool isGpu = true;
    static constexpr bool isParallel = false;
    static constexpr bool hasPerfectUpdate = false;

    using Scalar = ScalarT;
    using SysMatrix = GpuSystemMatrix<Scalar>;
    using SysVector = GpuSystemVector<Scalar>;
    using ResWork = GpuVector<Scalar>;
    using WellWork = GpuVector<Scalar>;
    // FlexibleSolverWrapper creates its own operator, so none is held here.
    struct ResOperator { };
    using ResComm = Dune::Amg::SequentialInformation;
    using ResSolver = detail::
        FlexibleSolverWrapper<GpuRRMatrix<Scalar>, GpuVector<Scalar>, Dune::Communication<int>>;
    // The device well sub-solver is the same wrapper over a device copy of D:
    // the block size (4 for the wells) is a runtime property of the matrix.
    using WellSolver = ResSolver;
    using WellCyclicReduction = GpuWellCyclicReduction<Scalar>;

    // Device copy of the well matrix D for the device well sub-solver.
    //
    // The GPU block ILU0 (bsrilu02 from cuSPARSE/hipSPARSE) does not pivot
    // inside the 4x4 blocks, and the well equations have zero diagonal entries
    // (for example a rate-controlled injector, whose control equation only
    // involves the rate).  So the rows of each block row i are reordered by a
    // permutation P_i, chosen by partial pivoting of the pivot block that block
    // ILU0 meets in row i: the diagonal block after the updates from the rows
    // above, computed on the host with Dune's block ILU0.  Reordering the rows
    // of a block row does not change the updates it passes to the rows below,
    // so block ILU0 of P*D meets the pivots of a pivoted block ILU0 of D.  The
    // well sub-solver solves (P*D) x = P*r, which has the same solution x.
    struct DeviceWellSystem {
        WWMatrix<Scalar> PD; // host copy of P*D
        WWMatrix<Scalar> lu; // scratch for the host block ILU0
        std::unique_ptr<GpuRRMatrix<Scalar>> gpuPD;
        std::vector<int> rowOrder; // (P*r)[k] = r[rowOrder[k]]
        std::optional<GpuVector<int>> gpuRowOrder;
    };

    static ResWork& res(SysVector& v)
    {
        return v.res;
    }
    static const ResWork& res(const SysVector& v)
    {
        return v.res;
    }
    static WellWork& well(SysVector& v)
    {
        return v.well;
    }
    static const WellWork& well(const SysVector& v)
    {
        return v.well;
    }

    // Work vectors are flat; sizes are given in blocks.
    static void resize(ResWork& v, std::size_t numBlocks, int blockSize)
    {
        v.resize(numBlocks * blockSize);
    }

    template <class Vec>
    static void setZero(Vec& v)
    {
        // A run without open wells has empty well vectors.
        if (v.dim() > 0) {
            v = 0.0;
        }
    }

    // y += x
    template <class Vec>
    static void add(Vec& y, const Vec& x)
    {
        if (y.dim() > 0) {
            y += x;
        }
    }

    // y -= M * x
    template <class Mat>
    static void mmv(const Mat& M, const GpuVector<Scalar>& x, GpuVector<Scalar>& y)
    {
        if (x.dim() > 0 && y.dim() > 0) {
            M.usmv(Scalar(-1), x, y);
        }
    }

    static const WWMatrix<Scalar>& cpuWellMatrix(const SysMatrix& S)
    {
        return **S.hostD;
    }

    static void updateResSolver(ResSolver& s)
    {
        s.update();
    }

    // Fill sys from D.  With newStructure the device objects are (re)built,
    // otherwise only their values are refreshed.
    static void setWellSystem(DeviceWellSystem& sys, const WWMatrix<Scalar>& D, bool newStructure)
    {
        sys.lu = D;
        // Leaves the inverse of the pivot block of each row on the diagonal.
        Dune::ILU::blockILU0Decomposition(sys.lu);

        if (newStructure) {
            sys.PD = D;
        }
        sys.rowOrder.resize(D.N() * numWellDofs);
        for (std::size_t i = 0; i < D.N(); ++i) {
            auto pivot = sys.lu[i][i];
            pivot.invert();
            const auto order = pivotRowOrder(pivot);
            for (int r = 0; r < numWellDofs; ++r) {
                sys.rowOrder[i * numWellDofs + r] = static_cast<int>(i * numWellDofs + order[r]);
            }
            auto dst = sys.PD[i].begin();
            for (auto src = D[i].begin(); src != D[i].end(); ++src, ++dst) {
                for (int r = 0; r < numWellDofs; ++r) {
                    (*dst)[r] = (*src)[order[r]];
                }
            }
        }

        if (newStructure) {
            sys.gpuPD = std::make_unique<GpuRRMatrix<Scalar>>(GpuRRMatrix<Scalar>::fromMatrix(sys.PD));
            sys.gpuRowOrder.emplace(sys.rowOrder);
        } else {
            sys.gpuPD->updateNonzeroValues(sys.PD);
            sys.gpuRowOrder->copyFromHost(sys.rowOrder);
        }
    }

    // pr = P*r
    static void permuteWellRhs(const DeviceWellSystem& sys, const WellWork& r, WellWork& pr)
    {
        r.prepareSendBuf(pr, *sys.gpuRowOrder);
    }

    // Row order of partial pivoting (largest magnitude in each column) on A:
    // row k of P*A is row order[k] of A, and P*A has an LU factorization
    // without pivoting.
    template <class Block>
    static std::array<int, Block::rows> pivotRowOrder(Block A)
    {
        constexpr int n = Block::rows;
        std::array<int, n> order;
        std::iota(order.begin(), order.end(), 0);
        for (int k = 0; k < n; ++k) {
            int p = k;
            for (int r = k + 1; r < n; ++r) {
                if (std::abs(A[r][k]) > std::abs(A[p][k])) {
                    p = r;
                }
            }
            if (p != k) {
                std::swap(A[p], A[k]);
                std::swap(order[p], order[k]);
            }
            if (A[k][k] == Scalar(0)) {
                continue;
            }
            for (int r = k + 1; r < n; ++r) {
                const Scalar f = A[r][k] / A[k][k];
                for (int c = k; c < n; ++c) {
                    A[r][c] -= f * A[k][c];
                }
            }
        }
        return order;
    }
};

// SystemPreconditioner on the GPU backend.  The reservoir operator type is a
// placeholder: FlexibleSolverWrapper builds its own.
template <typename Scalar>
using GpuSystemPreconditioner = SystemPreconditioner<Scalar,
                                                     typename GpuSystemBackend<Scalar>::ResOperator,
                                                     Dune::Amg::SequentialInformation,
                                                     GpuSystemBackend<Scalar>>;

} // namespace Opm::gpuistl

#endif // OPM_GPUSYSTEMBACKEND_HEADER_INCLUDED
