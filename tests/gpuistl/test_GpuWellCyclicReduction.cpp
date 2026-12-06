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

#define BOOST_TEST_MODULE TestGpuWellCyclicReduction
#include <boost/test/unit_test.hpp>

#include <opm/simulators/linalg/gpuistl/GpuVector.hpp>
#include <opm/simulators/linalg/gpuistl/GpuWellCyclicReduction.hpp>
#include <opm/simulators/linalg/system/SystemTypes.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

using namespace Opm;
using namespace Opm::gpuistl;

namespace
{

using Block = WWMatrix<double>::block_type;

// The diagonal block of a rate-controlled gas injector in SPE1CASE1: zero
// (0,0) entry, control equation as last row.
const Block injector = {{0.0, -0.327741, -0.327741, 0.0},
                        {0.0, 0.327741, 0.0, 0.0},
                        {-1.0, -19.1868, 69.6213, 1.37946e-6},
                        {1.0, 0.0, 0.0, 0.0}};

// Coupling of the block rows of one well: consecutive positions of a chain.
using Edge = std::pair<std::size_t, std::size_t>;

// Wells given as chains of the given lengths, placed one after the other;
// order maps chain positions to block rows (identity if empty).
std::vector<Edge>
chainEdges(const std::vector<std::size_t>& lengths, const std::vector<std::size_t>& order = {})
{
    std::vector<Edge> edges;
    std::size_t first = 0;
    for (const auto n : lengths) {
        for (std::size_t p = first; p + 1 < first + n; ++p) {
            edges.emplace_back(p, p + 1);
        }
        first += n;
    }
    if (!order.empty()) {
        for (auto& [i, j] : edges) {
            i = order[i];
            j = order[j];
        }
    }
    return edges;
}

// Random D with the given couplings.  Wells without couplings (standard
// wells) at even block rows get the injector block.  In multisegment wells
// every fifth diagonal block has a zero diagonal, with its dominant entries on
// the anti-diagonal, so that inverting it needs pivoting; the others are
// diagonally dominant.
//
// The injector block is not used inside chains: its inverse has entries of
// order 1e8 (the fourth unknown enters only through the 1.4e-6 entry), and
// with random O(1) couplings it is a poor pivot for any block elimination that
// takes it before its neighbours, as cyclic reduction does.
WWMatrix<double>
makeD(std::size_t n, const std::vector<Edge>& edges, unsigned seed)
{
    std::vector<std::vector<std::size_t>> pattern(n);
    for (std::size_t i = 0; i < n; ++i) {
        pattern[i].push_back(i);
    }
    std::vector<bool> coupled(n, false);
    for (const auto& [i, j] : edges) {
        coupled[i] = coupled[j] = true;
    }
    for (const auto& [i, j] : edges) {
        pattern[i].push_back(j);
        pattern[j].push_back(i);
    }
    WWMatrix<double> D(n, n, WWMatrix<double>::row_wise);
    for (auto row = D.createbegin(); row != D.createend(); ++row) {
        for (const auto c : pattern[row.index()]) {
            row.insert(c);
        }
    }
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (auto row = D.begin(); row != D.end(); ++row) {
        for (auto col = row->begin(); col != row->end(); ++col) {
            for (int i = 0; i < numWellDofs; ++i) {
                for (int j = 0; j < numWellDofs; ++j) {
                    (*col)[i][j] = dist(gen);
                }
            }
            if (col.index() == row.index()) {
                if (!coupled[row.index()] && row.index() % 2 == 0) {
                    *col = injector;
                } else if (coupled[row.index()] && row.index() % 5 == 1) {
                    for (int i = 0; i < numWellDofs; ++i) {
                        (*col)[i][i] = 0.0;
                        (*col)[i][numWellDofs - 1 - i] += 10.0;
                    }
                } else {
                    for (int i = 0; i < numWellDofs; ++i) {
                        (*col)[i][i] += 10.0;
                    }
                }
            }
        }
    }
    return D;
}

// Solve D x = r on the device and return |D x - r| / |r|.
double
relativeResidual(const GpuWellCyclicReduction<double>& cr, const WWMatrix<double>& D, unsigned seed)
{
    const std::size_t size = D.N() * numWellDofs;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> r(size);
    for (auto& v : r) {
        v = dist(gen);
    }
    GpuVector<double> gpuR(r);
    GpuVector<double> gpuX(size);
    cr.apply(gpuR, gpuX);
    const auto x = gpuX.asStdVector();

    WellVector<double> xb(D.N());
    WellVector<double> res(D.N());
    for (std::size_t i = 0; i < D.N(); ++i) {
        for (int k = 0; k < numWellDofs; ++k) {
            xb[i][k] = x[i * numWellDofs + k];
            res[i][k] = r[i * numWellDofs + k];
        }
    }
    D.mmv(xb, res);
    const double rnorm = std::sqrt(std::inner_product(r.begin(), r.end(), r.begin(), 0.0));
    return res.two_norm() / rnorm;
}

void
checkSolve(std::size_t n, const std::vector<Edge>& edges)
{
    const auto D = makeD(n, edges, 17);
    GpuWellCyclicReduction<double> cr(D);
    BOOST_REQUIRE(cr.isSupported());
    BOOST_REQUIRE(cr.factorize(D));
    BOOST_CHECK_LT(relativeResidual(cr, D, 5), 1e-12);
}

} // namespace

BOOST_AUTO_TEST_CASE(SingleChains)
{
    for (const std::size_t n : {1, 2, 3, 4, 7, 8, 64, 350}) {
        BOOST_TEST_CONTEXT("chain length " << n)
        {
            checkSolve(n, chainEdges({n}));
        }
    }
}

// Standard wells (with injector blocks) and multisegment wells together, as
// in the merged D.
BOOST_AUTO_TEST_CASE(SeveralWells)
{
    const std::vector<std::size_t> lengths {1, 350, 1, 23, 2, 272, 1};
    const std::size_t n = std::accumulate(lengths.begin(), lengths.end(), std::size_t {0});
    checkSolve(n, chainEdges(lengths));
}

// Longer than fits in shared memory: the work vector goes to global memory.
BOOST_AUTO_TEST_CASE(ChainLongerThanSharedMemory)
{
    const auto n = static_cast<std::size_t>(gpuistl::detail::wellCrMaxSharedChain<double>() + 500);
    checkSolve(n + 8, chainEdges({3, n, 5}));
}

// Segment numbering that does not follow the chain.
BOOST_AUTO_TEST_CASE(ShuffledNumbering)
{
    const std::size_t n = 100;
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), std::mt19937(3));
    checkSolve(n, chainEdges({40, 60}, order));
}

// New values, same structure.
BOOST_AUTO_TEST_CASE(Refactorize)
{
    const auto edges = chainEdges({1, 30, 2});
    const auto D1 = makeD(33, edges, 1);
    const auto D2 = makeD(33, edges, 2);
    GpuWellCyclicReduction<double> cr(D1);
    BOOST_REQUIRE(cr.factorize(D1));
    BOOST_CHECK_LT(relativeResidual(cr, D1, 5), 1e-12);
    BOOST_REQUIRE(cr.factorize(D2));
    BOOST_CHECK_LT(relativeResidual(cr, D2, 5), 1e-12);
}

// A branched well is not a chain.
BOOST_AUTO_TEST_CASE(BranchedWellIsNotSupported)
{
    const std::vector<Edge> edges {{0, 1}, {1, 2}, {1, 3}};
    const auto D = makeD(4, edges, 1);
    GpuWellCyclicReduction<double> cr(D);
    BOOST_CHECK(!cr.isSupported());
    BOOST_CHECK(!cr.unsupportedReason().empty());
}

// D is regular, but its middle block, which the first level eliminates, is
// zero: the reduction has no pivot there.
BOOST_AUTO_TEST_CASE(SingularPivotBlockIsReported)
{
    auto D = makeD(3, chainEdges({3}), 1);
    D[1][1] = 0.0;
    GpuWellCyclicReduction<double> cr(D);
    BOOST_REQUIRE(cr.isSupported());
    BOOST_CHECK(!cr.factorize(D));
}
