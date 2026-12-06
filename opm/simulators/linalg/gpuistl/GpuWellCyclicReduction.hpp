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
#ifndef OPM_GPUWELLCYCLICREDUCTION_HEADER_INCLUDED
#define OPM_GPUWELLCYCLICREDUCTION_HEADER_INCLUDED

#include <opm/simulators/linalg/gpuistl/GpuVector.hpp>
#include <opm/simulators/linalg/gpuistl/detail/wellCyclicReduction.hpp>
#include <opm/simulators/linalg/system/SystemTypes.hpp>

#include <dune/common/densematrix.hh>
#include <dune/common/fmatrix.hh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace Opm::gpuistl
{

// Direct solve of the well matrix D on the GPU by block cyclic reduction.
//
// D is block diagonal by well.  A standard well is one block; the blocks of a
// multisegment well couple each segment to its outlet and inlets, so a well
// with a single branch is a chain, and D restricted to it is block
// tridiagonal once its segments are ordered along the chain.  Cyclic
// reduction solves such a system in about 2*log2(n) parallel steps instead of
// the n sequential steps of a block LU.
//
// The factorization runs on the host, where D is assembled, once per update;
// the solve runs on the device, one workgroup per chain.  The 4x4 pivot blocks
// are inverted with partial pivoting inside the block, so the zero diagonal
// entries of the well equations need no reordering.  Cyclic reduction does not
// pivot between blocks, so a reduced pivot block may be singular although D is
// not; factorize() then returns false and the caller must solve otherwise.
// isSupported() is false if a well is not a chain (a branched multisegment
// well).
//
// Layout: the chains are numbered by their first block row in D.  Positions
// along a chain are numbered from an end.  At level l, with stride s = 2^l,
// the positions that are multiples of s are active; the odd ones among them
// (p % 2s == s) are eliminated and the even ones are kept.  The last active
// position, 0, is solved directly at level numLevels.
template <class Scalar>
class GpuWellCyclicReduction
{
    static constexpr int bs = numWellDofs;
    static_assert(bs == detail::wellCrBlockSize);
    using Block = Dune::FieldMatrix<Scalar, bs, bs>;

public:
    explicit GpuWellCyclicReduction(const WWMatrix<Scalar>& D)
    {
        buildChains(D);
        if (supported_) {
            buildLevels();
            uploadStructure(D.N());
        }
    }

    bool isSupported() const
    {
        return supported_;
    }

    // Why isSupported() is false.
    const std::string& unsupportedReason() const
    {
        return reason_;
    }

    // Factorize D, which must have the structure given to the constructor,
    // and upload the factors.  Returns false if a pivot block is singular;
    // the previous factors are then kept.
    bool factorize(const WWMatrix<Scalar>& D)
    {
        for (std::size_t c = 0; c + 1 < chainStart_.size(); ++c) {
            if (!factorizeChain(D, c)) {
                return false;
            }
        }
        uploadValues(fwdAlpha_, gpuFwdAlpha_);
        uploadValues(fwdGamma_, gpuFwdGamma_);
        uploadValues(bwdInv_, gpuBwdInv_);
        uploadValues(bwdLeftM_, gpuBwdLeftM_);
        uploadValues(bwdRightM_, gpuBwdRightM_);
        updateView();
        return true;
    }

    // sol = D^{-1} rhs
    void apply(const GpuVector<Scalar>& rhs, GpuVector<Scalar>& sol) const
    {
        detail::solveWellCyclicReduction(view_, rhs.data(), sol.data());
    }

private:
    bool supported_ = true;
    std::string reason_;

    // Structure, host side.
    std::vector<int> chainStart_; // [numChains + 1]
    std::vector<int> rows_; // block row of each chain position
    std::vector<int> levelStart_;
    std::vector<int> numLevels_;
    std::vector<int> fwdBegin_, fwdPos_, fwdLeft_, fwdRight_;
    std::vector<int> bwdBegin_, bwdPos_, bwdLeft_, bwdRight_;
    int maxChainLength_ = 0;

    // Factors, host side, bs*bs entries per forward or backward entry.
    std::vector<Scalar> fwdAlpha_, fwdGamma_;
    std::vector<Scalar> bwdInv_, bwdLeftM_, bwdRightM_;

    // Device copies.  Empty arrays stay unset.
    std::optional<GpuVector<int>> gpuChainStart_, gpuRows_, gpuLevelStart_, gpuNumLevels_;
    std::optional<GpuVector<int>> gpuFwdBegin_, gpuFwdPos_, gpuFwdLeft_, gpuFwdRight_;
    std::optional<GpuVector<int>> gpuBwdBegin_, gpuBwdPos_, gpuBwdLeft_, gpuBwdRight_;
    std::optional<GpuVector<Scalar>> gpuFwdAlpha_, gpuFwdGamma_;
    std::optional<GpuVector<Scalar>> gpuBwdInv_, gpuBwdLeftM_, gpuBwdRightM_;
    std::optional<GpuVector<Scalar>> gpuScratch_;
    detail::WellCyclicReductionView<Scalar> view_;

    void unsupported(const std::string& reason)
    {
        supported_ = false;
        reason_ = reason;
    }

    // Split the pattern of D into connected components and order each one
    // along its chain.
    void buildChains(const WWMatrix<Scalar>& D)
    {
        const int n = static_cast<int>(D.N());
        std::vector<std::vector<int>> neighbours(n);
        for (auto row = D.begin(); row != D.end(); ++row) {
            const int i = static_cast<int>(row.index());
            for (auto col = row->begin(); col != row->end(); ++col) {
                const int j = static_cast<int>(col.index());
                if (j == i) {
                    continue;
                }
                if (!D.exists(j, i)) {
                    unsupported("the well matrix pattern is not symmetric");
                    return;
                }
                neighbours[i].push_back(j);
            }
        }

        std::vector<int> component(n, -1);
        chainStart_.push_back(0);
        for (int seed = 0; seed < n; ++seed) {
            if (component[seed] >= 0) {
                continue;
            }
            // Collect the component of seed.
            const int id = static_cast<int>(chainStart_.size()) - 1;
            std::vector<int> members {seed};
            component[seed] = id;
            for (std::size_t k = 0; k < members.size(); ++k) {
                for (const int j : neighbours[members[k]]) {
                    if (component[j] < 0) {
                        component[j] = id;
                        members.push_back(j);
                    }
                }
            }
            // A connected graph is a path if it has size-1 edges and no
            // vertex of degree above 2.
            std::size_t degreeSum = 0;
            int end = -1;
            for (const int m : members) {
                const auto degree = neighbours[m].size();
                if (degree > 2) {
                    unsupported("a well is not a chain of segments (branched multisegment well)");
                    return;
                }
                degreeSum += degree;
                if (degree < 2 && (end < 0 || m < end)) {
                    end = m;
                }
            }
            if (degreeSum != 2 * (members.size() - 1) || end < 0) {
                unsupported("a well is not a chain of segments (branched multisegment well)");
                return;
            }
            // Walk the chain from its end with the lowest block row.
            int prev = -1;
            int cur = end;
            while (cur >= 0) {
                rows_.push_back(cur);
                int next = -1;
                for (const int j : neighbours[cur]) {
                    if (j != prev) {
                        next = j;
                    }
                }
                prev = cur;
                cur = next;
            }
            chainStart_.push_back(static_cast<int>(rows_.size()));
            maxChainLength_ = std::max(maxChainLength_, static_cast<int>(members.size()));
        }
    }

    void buildLevels()
    {
        for (std::size_t c = 0; c + 1 < chainStart_.size(); ++c) {
            const int n = chainStart_[c + 1] - chainStart_[c];
            int numLevels = 0;
            while ((1 << numLevels) < n) {
                ++numLevels;
            }
            levelStart_.push_back(static_cast<int>(fwdBegin_.size()));
            numLevels_.push_back(numLevels);
            // numLevels + 2 slots per chain in both begin arrays: levels
            // 0 .. numLevels and an end marker.
            for (int level = 0; level <= numLevels; ++level) {
                const int s = 1 << level;
                fwdBegin_.push_back(static_cast<int>(fwdPos_.size()));
                bwdBegin_.push_back(static_cast<int>(bwdPos_.size()));
                if (level == numLevels) {
                    bwdPos_.push_back(0);
                    bwdLeft_.push_back(-1);
                    bwdRight_.push_back(-1);
                    continue;
                }
                for (int p = s; p < n; p += 2 * s) {
                    bwdPos_.push_back(p);
                    bwdLeft_.push_back(p - s);
                    bwdRight_.push_back(p + s < n ? p + s : -1);
                }
                for (int p = 0; p < n; p += 2 * s) {
                    fwdPos_.push_back(p);
                    fwdLeft_.push_back(p - s >= 0 ? p - s : -1);
                    fwdRight_.push_back(p + s < n ? p + s : -1);
                }
            }
            fwdBegin_.push_back(static_cast<int>(fwdPos_.size()));
            bwdBegin_.push_back(static_cast<int>(bwdPos_.size()));
        }
        fwdAlpha_.assign(fwdPos_.size() * bs * bs, Scalar(0));
        fwdGamma_.assign(fwdPos_.size() * bs * bs, Scalar(0));
        bwdInv_.assign(bwdPos_.size() * bs * bs, Scalar(0));
        bwdLeftM_.assign(bwdPos_.size() * bs * bs, Scalar(0));
        bwdRightM_.assign(bwdPos_.size() * bs * bs, Scalar(0));
    }

    static Block multiply(const Block& X, const Block& Y)
    {
        Block Z(Scalar(0));
        for (int i = 0; i < bs; ++i) {
            for (int k = 0; k < bs; ++k) {
                for (int j = 0; j < bs; ++j) {
                    Z[i][j] += X[i][k] * Y[k][j];
                }
            }
        }
        return Z;
    }

    static void store(const Block& M, std::vector<Scalar>& dst, int entry)
    {
        for (int i = 0; i < bs; ++i) {
            for (int j = 0; j < bs; ++j) {
                dst[(entry * bs + i) * bs + j] = M[i][j];
            }
        }
    }

    static bool invert(Block& M)
    {
        try {
            M.invert();
        } catch (const Dune::FMatrixError&) {
            return false;
        }
        for (int i = 0; i < bs; ++i) {
            for (int j = 0; j < bs; ++j) {
                if (!std::isfinite(M[i][j])) {
                    return false;
                }
            }
        }
        return true;
    }

    // The level loop of the cyclic reduction on chain c.  The A, B and C of a
    // position couple it to the positions s below, itself and s above, at
    // the current stride s.
    bool factorizeChain(const WWMatrix<Scalar>& D, std::size_t c)
    {
        const int first = chainStart_[c];
        const int n = chainStart_[c + 1] - first;
        std::vector<Block> A(n, Block(Scalar(0)));
        std::vector<Block> B(n);
        std::vector<Block> C(n, Block(Scalar(0)));
        std::vector<Block> inv(n);
        for (int p = 0; p < n; ++p) {
            const int row = rows_[first + p];
            B[p] = D[row][row];
            if (p > 0) {
                A[p] = D[row][rows_[first + p - 1]];
            }
            if (p + 1 < n) {
                C[p] = D[row][rows_[first + p + 1]];
            }
        }

        const int lo = levelStart_[c];
        for (int level = 0; level <= numLevels_[c]; ++level) {
            for (int e = bwdBegin_[lo + level]; e < bwdBegin_[lo + level + 1]; ++e) {
                const int p = bwdPos_[e];
                inv[p] = B[p];
                if (!invert(inv[p])) {
                    return false;
                }
                store(inv[p], bwdInv_, e);
                if (bwdLeft_[e] >= 0) {
                    store(multiply(inv[p], A[p]), bwdLeftM_, e);
                }
                if (bwdRight_[e] >= 0) {
                    store(multiply(inv[p], C[p]), bwdRightM_, e);
                }
            }
            for (int e = fwdBegin_[lo + level]; e < fwdBegin_[lo + level + 1]; ++e) {
                const int p = fwdPos_[e];
                const int l = fwdLeft_[e];
                const int r = fwdRight_[e];
                Block newA(Scalar(0));
                Block newC(Scalar(0));
                if (l >= 0) {
                    const Block alpha = multiply(A[p], inv[l]);
                    B[p] -= multiply(alpha, C[l]);
                    newA = multiply(alpha, A[l]);
                    newA *= Scalar(-1);
                    store(alpha, fwdAlpha_, e);
                }
                if (r >= 0) {
                    const Block gamma = multiply(C[p], inv[r]);
                    B[p] -= multiply(gamma, A[r]);
                    newC = multiply(gamma, C[r]);
                    newC *= Scalar(-1);
                    store(gamma, fwdGamma_, e);
                }
                A[p] = newA;
                C[p] = newC;
            }
        }
        return true;
    }

    template <class T>
    static void upload(const std::vector<T>& host, std::optional<GpuVector<T>>& device)
    {
        device.reset();
        if (!host.empty()) {
            device.emplace(host);
        }
    }

    static void uploadValues(const std::vector<Scalar>& host, std::optional<GpuVector<Scalar>>& device)
    {
        if (!host.empty()) {
            device->copyFromHost(host.data(), host.size());
        }
    }

    template <class T>
    static const T* ptr(const std::optional<GpuVector<T>>& v)
    {
        return v ? v->data() : nullptr;
    }

    void uploadStructure(std::size_t numBlockRows)
    {
        upload(chainStart_, gpuChainStart_);
        upload(rows_, gpuRows_);
        upload(levelStart_, gpuLevelStart_);
        upload(numLevels_, gpuNumLevels_);
        upload(fwdBegin_, gpuFwdBegin_);
        upload(fwdPos_, gpuFwdPos_);
        upload(fwdLeft_, gpuFwdLeft_);
        upload(fwdRight_, gpuFwdRight_);
        upload(bwdBegin_, gpuBwdBegin_);
        upload(bwdPos_, gpuBwdPos_);
        upload(bwdLeft_, gpuBwdLeft_);
        upload(bwdRight_, gpuBwdRight_);
        upload(fwdAlpha_, gpuFwdAlpha_);
        upload(fwdGamma_, gpuFwdGamma_);
        upload(bwdInv_, gpuBwdInv_);
        upload(bwdLeftM_, gpuBwdLeftM_);
        upload(bwdRightM_, gpuBwdRightM_);
        gpuScratch_.reset();
        if (maxChainLength_ > detail::wellCrMaxSharedChain<Scalar>()) {
            gpuScratch_.emplace(numBlockRows * bs);
        }
        updateView();
    }

    void updateView()
    {
        view_.numChains = static_cast<int>(chainStart_.size()) - 1;
        view_.chainStart = ptr(gpuChainStart_);
        view_.rows = ptr(gpuRows_);
        view_.levelStart = ptr(gpuLevelStart_);
        view_.numLevels = ptr(gpuNumLevels_);
        view_.fwdBegin = ptr(gpuFwdBegin_);
        view_.fwdPos = ptr(gpuFwdPos_);
        view_.fwdLeft = ptr(gpuFwdLeft_);
        view_.fwdRight = ptr(gpuFwdRight_);
        view_.fwdAlpha = ptr(gpuFwdAlpha_);
        view_.fwdGamma = ptr(gpuFwdGamma_);
        view_.bwdBegin = ptr(gpuBwdBegin_);
        view_.bwdPos = ptr(gpuBwdPos_);
        view_.bwdLeft = ptr(gpuBwdLeft_);
        view_.bwdRight = ptr(gpuBwdRight_);
        view_.bwdInv = ptr(gpuBwdInv_);
        view_.bwdLeftM = ptr(gpuBwdLeftM_);
        view_.bwdRightM = ptr(gpuBwdRightM_);
        view_.scratch = gpuScratch_ ? gpuScratch_->data() : nullptr;
        view_.maxChainLength = maxChainLength_;
    }
};

} // namespace Opm::gpuistl

#endif // OPM_GPUWELLCYCLICREDUCTION_HEADER_INCLUDED
