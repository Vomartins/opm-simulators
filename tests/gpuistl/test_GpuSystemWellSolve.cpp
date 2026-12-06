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

#define BOOST_TEST_MODULE TestGpuSystemWellSolve
#include <boost/test/unit_test.hpp>

#include <opm/simulators/linalg/PropertyTree.hpp>
#include <opm/simulators/linalg/gpuistl/GpuSystemBackend.hpp>
#include <opm/simulators/linalg/gpuistl/GpuSystemTypes.hpp>
#include <opm/simulators/linalg/gpuistl/detail/FlexibleSolverWrapper.hpp>
#include <opm/simulators/linalg/system/SystemTypes.hpp>

#include <dune/common/parallel/communication.hh>

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Opm;
using namespace Opm::gpuistl;

namespace
{

template <class Matrix>
std::size_t
rows(const Matrix& m)
{
    return m.N();
}

template <class Matrix>
std::size_t
cols(const Matrix& m)
{
    return m.M();
}

// Diagonal blocks are diagonally dominant, so every block is invertible
// without pivoting.
template <class Matrix>
void
setValues(Matrix& m, double offset)
{
    for (auto row = m.begin(); row != m.end(); ++row) {
        for (auto col = row->begin(); col != row->end(); ++col) {
            const bool diagonal = rows(m) == cols(m) && col.index() == row.index();
            for (std::size_t i = 0; i < col->N(); ++i) {
                for (std::size_t j = 0; j < col->M(); ++j) {
                    const double v = 0.1 * (offset + i + 2.0 * j + row.index() + 0.5 * col.index());
                    (*col)[i][j] = (diagonal && i == j) ? 20.0 + offset + i : v;
                }
            }
        }
    }
}

// Block matrix with the given pattern and the values of setValues().
template <class Matrix>
Matrix
makeMatrix(std::size_t rows,
           std::size_t cols,
           const std::vector<std::vector<std::size_t>>& pattern,
           double offset)
{
    Matrix m(rows, cols, Matrix::row_wise);
    for (auto row = m.createbegin(); row != m.createend(); ++row) {
        for (const auto c : pattern[row.index()]) {
            row.insert(c);
        }
    }
    setValues(m, offset);
    return m;
}

// Give standard well 2 the diagonal block of a rate-controlled gas injector
// (taken from SPE1CASE1): its (0,0) entry is zero and the control equation
// [1 0 0 0] is the last row, so a block LU without pivoting breaks down.
void
setInjectorBlock(WWMatrix<double>& D)
{
    D[1][1] = {{0.0, -0.327741, -0.327741, 0.0},
               {0.0, 0.327741, 0.0, 0.0},
               {-1.0, -19.1868, 69.6213, 1.37946e-6},
               {1.0, 0.0, 0.0, 0.0}};
}

WWMatrix<double>
withInjector(WWMatrix<double> D)
{
    setInjectorBlock(D);
    return D;
}

using Pattern = std::vector<std::vector<std::size_t>>;

// Well blocks 2, 3, 4 form a multisegment well whose segments are a chain.
const Pattern chainWellPattern {{0}, {1}, {2, 3}, {2, 3, 4}, {3, 4}};
// The same well with a branch: segments 3 and 4 both have segment 2 as outlet.
const Pattern branchedWellPattern {{0}, {1}, {2, 3, 4}, {2, 3}, {2, 4}};

// Four reservoir cells in a chain and three wells: two standard wells (one
// block each) and a multisegment well with three segments.  The merged well
// matrix D therefore has the block-diagonal layout of the WellMatrixMerger
// output.
struct WellSystem {
    static constexpr std::size_t numCells = 4;
    static constexpr std::size_t numWellBlocks = 5;

    RRMatrix<double> A = makeMatrix<RRMatrix<double>>(
        numCells, numCells, {{0, 1}, {0, 1, 2}, {1, 2, 3}, {2, 3}}, 1.0);
    // Well block rows: standard well 1 -> cell 0, standard well 2 -> cell 3,
    // segments of the multisegment well -> cells 1, 2, 2.
    WRMatrix<double> B
        = makeMatrix<WRMatrix<double>>(numWellBlocks, numCells, {{0}, {3}, {1}, {2}, {2}}, 2.0);
    RWMatrix<double> C
        = makeMatrix<RWMatrix<double>>(numCells, numWellBlocks, {{0}, {2}, {3, 4}, {1}}, -1.0);
    WWMatrix<double> D;

    GpuRRMatrix<double> gpuA = GpuRRMatrix<double>::fromMatrix(A);
    GpuWRMatrix<double> gpuB = makeScalarGpuMatrix(B);
    GpuRWMatrix<double> gpuC = makeScalarGpuMatrix(C);
    GpuWWMatrix<double> gpuD = makeScalarGpuMatrix(D);
    GpuSystemMatrix<double> S;

    explicit WellSystem(const Pattern& wellPattern = chainWellPattern)
        : D(withInjector(makeMatrix<WWMatrix<double>>(numWellBlocks, numWellBlocks, wellPattern, 3.0)))
    {
        S.A = &gpuA;
        S.B = &gpuB;
        S.C = &gpuC;
        S.D = &gpuD;
        *S.hostD = &D;
    }

    // New values in all blocks, as after a Newton update.
    void changeValues()
    {
        setValues(A, 2.0);
        setValues(B, 1.5);
        setValues(C, -0.5);
        setValues(D, 4.0);
        setInjectorBlock(D);
        gpuA.updateNonzeroValues(A);
        std::vector<double> scratch;
        updateScalarGpuMatrix(B, gpuB, scratch);
        updateScalarGpuMatrix(C, gpuC, scratch);
        updateScalarGpuMatrix(D, gpuD, scratch);
    }
};

PropertyTree
makePrm(const std::string& wellSolver, const std::string& wellPreconditioner)
{
    PropertyTree prm;
    for (const std::string sub : {"reservoir_solver", "reservoir_smoother"}) {
        prm.put(sub + ".solver", std::string("loopsolver"));
        prm.put(sub + ".maxiter", 1);
        prm.put(sub + ".tol", 1e-2);
        prm.put(sub + ".verbosity", 0);
        prm.put(sub + ".preconditioner.type", std::string("ilu0"));
    }
    prm.put("well_solver.solver", wellSolver);
    prm.put("well_solver.maxiter", 1);
    prm.put("well_solver.tol", 1e-2);
    prm.put("well_solver.verbosity", 0);
    if (!wellPreconditioner.empty()) {
        prm.put("well_solver.preconditioner.type", wellPreconditioner);
    }
    return prm;
}

GpuSystemPreconditioner<double>
makePreconditioner(const GpuSystemMatrix<double>& S, const PropertyTree& prm)
{
    return GpuSystemPreconditioner<double>(
        S, std::function<GpuSystemVector<double>()>(), /*pressureIndex=*/0, prm);
}

GpuSystemVector<double>
makeRhs()
{
    std::vector<double> res(WellSystem::numCells * numResDofs);
    std::vector<double> well(WellSystem::numWellBlocks * numWellDofs);
    for (std::size_t i = 0; i < res.size(); ++i) {
        res[i] = 1.0 + 0.3 * i;
    }
    for (std::size_t i = 0; i < well.size(); ++i) {
        well[i] = -0.5 + 0.2 * i;
    }
    GpuSystemVector<double> d(res.size(), well.size());
    d.res.copyFromHost(res);
    d.well.copyFromHost(well);
    return d;
}

void
checkSameApply(GpuSystemPreconditioner<double>& device, GpuSystemPreconditioner<double>& host)
{
    const auto d = makeRhs();
    GpuSystemVector<double> vDevice(d.res.dim(), d.well.dim());
    GpuSystemVector<double> vHost(d.res.dim(), d.well.dim());
    device.apply(vDevice, d);
    host.apply(vHost, d);

    const auto resDevice = vDevice.res.asStdVector();
    const auto resHost = vHost.res.asStdVector();
    for (std::size_t i = 0; i < resHost.size(); ++i) {
        BOOST_CHECK_CLOSE(resDevice[i], resHost[i], 1e-8);
    }
    const auto wellDevice = vDevice.well.asStdVector();
    const auto wellHost = vHost.well.asStdVector();
    for (std::size_t i = 0; i < wellHost.size(); ++i) {
        BOOST_CHECK_CLOSE(wellDevice[i], wellHost[i], 1e-8);
    }
}

} // namespace

// Block ILU0 is exact for standard wells and for a multisegment well whose
// segments form a chain, so the device well solve must reproduce the host
// UMFPACK solve, before and after new values are written into the matrices.
// The injector block needs the row reordering of the device well system.
BOOST_AUTO_TEST_CASE(DeviceWellSolveMatchesUmfpack)
{
    WellSystem s;
    auto device = makePreconditioner(s.S, makePrm("preconditioner2inverseoperator", "ilu0"));
    auto host = makePreconditioner(s.S, makePrm("umfpack", ""));
    checkSameApply(device, host);

    s.changeValues();
    device.update();
    host.update();
    checkSameApply(device, host);
}

// The cyclic reduction is a direct solve, so it reproduces UMFPACK on any D
// whose wells are chains.
BOOST_AUTO_TEST_CASE(CyclicReductionMatchesUmfpack)
{
    WellSystem s;
    auto device = makePreconditioner(s.S, makePrm("cyclic_reduction", ""));
    auto host = makePreconditioner(s.S, makePrm("umfpack", ""));
    checkSameApply(device, host);

    s.changeValues();
    device.update();
    host.update();
    checkSameApply(device, host);
}

// A branched well is solved by UMFPACK on the host instead.
BOOST_AUTO_TEST_CASE(CyclicReductionFallsBackForBranchedWells)
{
    WellSystem s(branchedWellPattern);
    auto device = makePreconditioner(s.S, makePrm("cyclic_reduction", ""));
    auto host = makePreconditioner(s.S, makePrm("umfpack", ""));
    checkSameApply(device, host);

    s.changeValues();
    device.update();
    host.update();
    checkSameApply(device, host);
}

BOOST_AUTO_TEST_CASE(DeviceWellSolveWithLoopSolver)
{
    WellSystem s;
    auto prm = makePrm("loopsolver", "ilu0");
    prm.put("well_solver.maxiter", 3);
    prm.put("well_solver.tol", 0.0);
    auto device = makePreconditioner(s.S, prm);
    auto host = makePreconditioner(s.S, makePrm("umfpack", ""));
    checkSameApply(device, host);
}

BOOST_AUTO_TEST_CASE(DeviceWellSolveRejectsUnsupportedConfigurations)
{
    WellSystem s;
    // Not stationary: flexgmres, which a Krylov well solver needs, is not
    // available on the GPU.
    BOOST_CHECK_THROW(makePreconditioner(s.S, makePrm("bicgstab", "ilu0")), std::invalid_argument);
    // The other GPU preconditioners do not handle the 4x4 well blocks.
    for (const std::string prec : {"dilu", "jac", "opmilu0"}) {
        BOOST_CHECK_THROW(makePreconditioner(s.S, makePrm("preconditioner2inverseoperator", prec)),
                          std::invalid_argument);
    }
}

// The OPM GPU ILU0 inverts the diagonal blocks with invBlockInPlace, which
// only implements block sizes up to 3.
BOOST_AUTO_TEST_CASE(OpmGpuILU0RejectsBlockSizeFour)
{
    WellSystem s;
    const auto gpuD = GpuRRMatrix<double>::fromMatrix(s.D);
    PropertyTree prm;
    prm.put("solver", std::string("preconditioner2inverseoperator"));
    prm.put("preconditioner.type", std::string("opmilu0"));
    using Wrapper
        = gpuistl::detail::FlexibleSolverWrapper<GpuRRMatrix<double>, GpuVector<double>, Dune::Communication<int>>;
    BOOST_CHECK_THROW(Wrapper(gpuD,
                              /*parallel=*/false,
                              prm,
                              /*pressureIndex=*/0,
                              std::function<GpuVector<double>()>(),
                              /*forceSerial=*/true,
                              /*comm=*/nullptr),
                      std::invalid_argument);
}
