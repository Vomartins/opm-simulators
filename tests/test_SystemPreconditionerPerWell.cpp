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
#define BOOST_TEST_MODULE OPM_test_SystemPreconditionerPerWell
#include <boost/test/unit_test.hpp>

#include <opm/simulators/linalg/PropertyTree.hpp>
#include <opm/simulators/linalg/system/SystemPreconditioner.hpp>
#include <opm/simulators/linalg/system/SystemTypes.hpp>

#include <dune/common/indices.hh>

#include <cmath>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace {

using Scalar = double;
using RRMatrix = Opm::RRMatrix<Scalar>;
using RWMatrix = Opm::RWMatrix<Scalar>;
using WRMatrix = Opm::WRMatrix<Scalar>;
using WWMatrix = Opm::WWMatrix<Scalar>;
using SystemVector = Opm::SystemVector<Scalar>;
using Preconditioner = Opm::SystemPreconditioner<Scalar, Opm::SeqResOperator<Scalar>>;

constexpr auto _0 = Dune::Indices::_0;
constexpr auto _1 = Dune::Indices::_1;

// The fixture models 4 reservoir cells and 3 wells:
//   well 0 - a standard well, 1 block row, perforating cells 0 and 1
//   well 1 - a multisegment well, 3 block rows (segments)
//   well 2 - a standard well, 1 block row, perforating cell 3
constexpr std::size_t numCells = 4;
constexpr std::size_t numWellBlocks = 5; // 1 + 3 + 1

struct BlockSpec
{
    std::size_t column;
    Scalar base;
};

using MatrixPattern = std::vector<std::vector<BlockSpec>>;

// Distinct, non-symmetric values.  Blocks on the diagonal of a square matrix
// get a large diagonal so that A and D are safely non-singular.
template <class Block>
Block makeBlock(const Scalar base, const bool onDiagonal)
{
    Block block;
    for (int row = 0; row < Block::rows; ++row) {
        for (int col = 0; col < Block::cols; ++col) {
            block[row][col] = 0.01 * (base + 3.0 * row + 7.0 * col + 0.25 * row * col);
        }
        if (onDiagonal && row < Block::cols) {
            block[row][row] += 10.0 + base;
        }
    }
    return block;
}

template <class Matrix>
Matrix buildMatrix(const std::size_t rows,
                   const std::size_t cols,
                   const MatrixPattern& pattern,
                   const bool square)
{
    std::size_t nonzeroes = 0;
    for (const auto& row : pattern) {
        nonzeroes += row.size();
    }

    Matrix matrix(rows, cols, nonzeroes, Matrix::row_wise);
    for (auto row = matrix.createbegin(); row != matrix.createend(); ++row) {
        for (const auto& e : pattern[row.index()]) {
            row.insert(e.column);
        }
    }
    for (std::size_t row = 0; row < rows; ++row) {
        for (const auto& e : pattern[row]) {
            matrix[row][e.column]
                = makeBlock<typename Matrix::block_type>(e.base, square && e.column == row);
        }
    }
    return matrix;
}

struct Fixture
{
    RRMatrix A;
    RWMatrix C;
    WRMatrix B;
    WWMatrix D;
    Opm::SystemMatrix<Scalar> S;
    SystemVector d;

    Fixture()
    {
        A = buildMatrix<RRMatrix>(numCells, numCells,
                                  {{{0, 1.0}, {1, 2.0}},
                                   {{0, 3.0}, {1, 4.0}, {2, 5.0}},
                                   {{1, 6.0}, {2, 7.0}, {3, 8.0}},
                                   {{2, 9.0}, {3, 10.0}}},
                                  true);

        C = buildMatrix<RWMatrix>(numCells, numWellBlocks,
                                  {{{0, 11.0}},
                                   {{0, 12.0}},
                                   {{2, 14.0}},
                                   {{3, 16.0}, {4, 17.0}}},
                                  false);

        B = buildMatrix<WRMatrix>(numWellBlocks, numCells,
                                  {{{0, 18.0}, {1, 19.0}},
                                   {},
                                   {{2, 20.0}},
                                   {{3, 21.0}},
                                   {{3, 22.0}}},
                                  false);

        // Block diagonal by well; the multisegment well is a 3-segment chain.
        D = buildMatrix<WWMatrix>(numWellBlocks, numWellBlocks,
                                  {{{0, 23.0}},
                                   {{1, 24.0}, {2, 25.0}},
                                   {{1, 26.0}, {2, 27.0}, {3, 28.0}},
                                   {{2, 29.0}, {3, 30.0}},
                                   {{4, 31.0}}},
                                  true);

        S.A = &A;
        S.C = &C;
        S.B = &B;
        S.D = &D;

        d[_0].resize(numCells);
        for (std::size_t c = 0; c < numCells; ++c) {
            for (int i = 0; i < Opm::numResDofs; ++i) {
                d[_0][c][i] = 1.0 + 0.5 * c - 0.3 * i;
            }
        }
        d[_1].resize(numWellBlocks);
        for (std::size_t wb = 0; wb < numWellBlocks; ++wb) {
            for (int i = 0; i < Opm::numWellDofs; ++i) {
                d[_1][wb][i] = -0.4 + 0.9 * wb + 0.2 * i;
            }
        }
    }
};

// system_cpr configuration with plain ILU0 reservoir sub-solvers (no CPR, so
// no weights are needed) and the given well solver.
Opm::PropertyTree makeConfig(const std::string& wellSolver, const bool perWell)
{
    Opm::PropertyTree prm;
    prm.put("type", std::string {"system_cpr"});
    prm.put("per_well_solve", perWell);
    for (const std::string sub : {"reservoir_solver", "reservoir_smoother"}) {
        prm.put(sub + ".solver", std::string {"preconditioner2inverseoperator"});
        prm.put(sub + ".preconditioner.type", std::string {"ilu0"});
    }
    if (wellSolver == "umfpack") {
        prm.put("well_solver.solver", std::string {"umfpack"});
    } else if (wellSolver == "ilu0") {
        prm.put("well_solver.solver", std::string {"preconditioner2inverseoperator"});
        prm.put("well_solver.preconditioner.type", std::string {"ilu0"});
    } else {
        prm.put("well_solver.solver", std::string {"loopsolver"});
        prm.put("well_solver.maxiter", 10);
        prm.put("well_solver.tol", 1e-30);
        prm.put("well_solver.verbosity", 0);
        prm.put("well_solver.preconditioner.type", std::string {"ilu0"});
    }
    return prm;
}

SystemVector applyPrec(Preconditioner& prec, const SystemVector& d)
{
    SystemVector v = d;
    v = 0.0;
    prec.apply(v, d);
    return v;
}

void checkClose(const SystemVector& x, const SystemVector& y)
{
    BOOST_REQUIRE_EQUAL(x[_0].size(), y[_0].size());
    BOOST_REQUIRE_EQUAL(x[_1].size(), y[_1].size());
    for (std::size_t c = 0; c < x[_0].size(); ++c) {
        for (int i = 0; i < Opm::numResDofs; ++i) {
            BOOST_CHECK_SMALL(x[_0][c][i] - y[_0][c][i], 1e-12 * (1.0 + std::abs(y[_0][c][i])));
        }
    }
    for (std::size_t wb = 0; wb < x[_1].size(); ++wb) {
        for (int i = 0; i < Opm::numWellDofs; ++i) {
            BOOST_CHECK_SMALL(x[_1][wb][i] - y[_1][wb][i], 1e-12 * (1.0 + std::abs(y[_1][wb][i])));
        }
    }
}

const std::vector<std::string> wellSolvers {"umfpack", "ilu0", "loopsolver_ilu0"};

} // namespace

BOOST_AUTO_TEST_CASE(DiagonalBlockOffsetsFindsWells)
{
    Fixture f;
    const std::vector<std::size_t> expected {0, 1, 4, 5};
    BOOST_CHECK(Opm::diagonalBlockOffsets(f.D) == expected);
}

BOOST_AUTO_TEST_CASE(DiagonalBlockOffsetsOfEmptyMatrix)
{
    const WWMatrix D;
    BOOST_CHECK(Opm::diagonalBlockOffsets(D).empty());
}

BOOST_AUTO_TEST_CASE(DiagonalBlockOffsetsFollowsOneSidedCoupling)
{
    // Row 2 couples back to column 0 only: rows 0..2 form one block even
    // though rows 0 and 1 reach no further than themselves.
    const auto D = buildMatrix<WWMatrix>(4, 4,
                                         {{{0, 1.0}},
                                          {{1, 2.0}},
                                          {{0, 3.0}, {2, 4.0}},
                                          {{3, 5.0}}},
                                         true);
    const std::vector<std::size_t> expected {0, 3, 4};
    BOOST_CHECK(Opm::diagonalBlockOffsets(D) == expected);
}

BOOST_AUTO_TEST_CASE(PerWellSolveMatchesMergedSolve)
{
    for (const auto& wellSolver : wellSolvers) {
        BOOST_TEST_MESSAGE("well solver: " << wellSolver);
        Fixture f;
        Preconditioner merged(f.S, {}, 0, makeConfig(wellSolver, false));
        Preconditioner perWell(f.S, {}, 0, makeConfig(wellSolver, true));
        checkClose(applyPrec(perWell, f.d), applyPrec(merged, f.d));
    }
}

BOOST_AUTO_TEST_CASE(PerWellSolveFollowsUpdatedValues)
{
    for (const auto& wellSolver : wellSolvers) {
        BOOST_TEST_MESSAGE("well solver: " << wellSolver);
        Fixture f;
        Preconditioner perWell(f.S, {}, 0, makeConfig(wellSolver, true));
        const auto before = applyPrec(perWell, f.d);

        // New values, same structure, as between Newton iterations.
        for (auto row = f.D.begin(); row != f.D.end(); ++row) {
            for (auto it = row->begin(); it != row->end(); ++it) {
                *it *= 1.5;
                if (it.index() == row.index()) {
                    for (int i = 0; i < Opm::numWellDofs; ++i) {
                        (*it)[i][i] += 2.0;
                    }
                }
            }
        }
        perWell.update();

        Preconditioner fresh(f.S, {}, 0, makeConfig(wellSolver, false));
        const auto after = applyPrec(perWell, f.d);
        checkClose(after, applyPrec(fresh, f.d));
        BOOST_CHECK_GT(std::abs(after[_1][2][0] - before[_1][2][0]), 1e-8);
    }
}

BOOST_AUTO_TEST_CASE(PerWellSolveFollowsChangedWellStructure)
{
    Fixture f;
    Preconditioner perWell(f.S, {}, 0, makeConfig("umfpack", true));

    // Drop the last well: D, B and C lose their last block row/column.
    WWMatrix D = buildMatrix<WWMatrix>(4, 4,
                                       {{{0, 23.0}},
                                        {{1, 24.0}, {2, 25.0}},
                                        {{1, 26.0}, {2, 27.0}, {3, 28.0}},
                                        {{2, 29.0}, {3, 30.0}}},
                                       true);
    RWMatrix C = buildMatrix<RWMatrix>(numCells, 4,
                                       {{{0, 11.0}}, {{0, 12.0}}, {{2, 14.0}}, {{3, 16.0}}},
                                       false);
    WRMatrix B = buildMatrix<WRMatrix>(4, numCells,
                                       {{{0, 18.0}, {1, 19.0}}, {}, {{2, 20.0}}, {{3, 21.0}}},
                                       false);
    f.S.D = &D;
    f.S.C = &C;
    f.S.B = &B;
    perWell.updateForChangedWellStructure();

    SystemVector d = f.d;
    d[_1].resize(4);
    Preconditioner fresh(f.S, {}, 0, makeConfig("umfpack", false));
    checkClose(applyPrec(perWell, d), applyPrec(fresh, d));
}
