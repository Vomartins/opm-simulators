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
#ifndef OPM_SYSTEMPRECONDITIONER_HEADER_INCLUDED
#define OPM_SYSTEMPRECONDITIONER_HEADER_INCLUDED

#include <opm/simulators/linalg/FlexibleSolver.hpp>
#include <opm/simulators/linalg/PreconditionerWithUpdate.hpp>
#include <opm/simulators/linalg/PropertyTree.hpp>
#include <opm/simulators/linalg/system/CpuSystemBackend.hpp>
#include <opm/simulators/linalg/system/MultiComm.hpp>
#include <opm/simulators/linalg/system/SystemCprwPressureStage.hpp>
#include <opm/simulators/linalg/system/SystemTypes.hpp>

#include <opm/common/ErrorMacros.hpp>
#include <opm/common/OpmLog/OpmLog.hpp>
#include <opm/material/common/ConditionalStorage.hpp>

#include <dune/istl/operators.hh>
#include <dune/istl/paamg/pinfo.hh>

#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace Opm {

// Reservoir operator/comm types used as template arguments.
template<typename Scalar>
using SeqResOperator = Dune::MatrixAdapter<RRMatrix<Scalar>, ResVector<Scalar>, ResVector<Scalar>>;

#if HAVE_MPI
using ParResComm = Dune::OwnerOverlapCopyCommunication<int, int>;
template<typename Scalar>
using ParResOperator = Dune::OverlappingSchwarzOperator<RRMatrix<Scalar>, ResVector<Scalar>, ResVector<Scalar>, ParResComm>;
#endif

namespace detail {
// Device well sub-solver.  Only the GPU backend has one; the CPU
// specialization is empty.
template <class Backend, bool isGpu = Backend::isGpu>
struct DeviceWellSolve {
};

template <class Backend>
struct DeviceWellSolve<Backend, true> {
    // Iterative solver (ILU0) on a device copy of D.  The solver refers to the
    // device matrix in system, so it is declared after it and destroyed first.
    typename Backend::DeviceWellSystem system;
    std::unique_ptr<typename Backend::WellSolver> solver;
    // Direct solver (cyclic_reduction).
    std::unique_ptr<typename Backend::WellCyclicReduction> cr;
    // The cyclic reduction cannot solve the current D (a branched well, or a
    // singular pivot block), so umfpack solves it on the host instead.
    bool hostFallback = false;
};
} // namespace detail

// Preconditioner for the coupled reservoir-well system.
//
// The Backend traits struct supplies the matrix, vector and sub-solver types,
// so that sequential, parallel and GPU runs share one implementation.  It
// defaults to CpuSystemBackend<Scalar, ResOp, ResComm>; the GPU solver uses
// gpuistl::GpuSystemBackend (see gpuistl::GpuSystemPreconditioner).
// The 3-stage algorithm:
//   1. Reservoir CPR solve
//   2. Well solve + reservoir smoothing
//   3. Final well solve
//
// For parallel runs, copyOwnerToAll synchronises overlap DOFs before
// each reservoir sub-solve.
//
// On the GPU backend the reservoir sub-solvers run on the device.  The well
// sub-solver runs on the device too, unless it is umfpack, which runs on the
// CPU on the host copy of D, with the right-hand side and solution copied
// across.  On the device, cyclic_reduction is a direct solve for wells whose
// segments form a chain, and falls back to umfpack on the host otherwise;
// the other choices are stationary iterations with block ILU0.
// The CPRW pressure stage (add_wells) is CPU only.
template <class Scalar,
          class ResOp,
          class ResComm = Dune::Amg::SequentialInformation,
          class Backend = CpuSystemBackend<Scalar, ResOp, ResComm>>
class SystemPreconditioner : public Dune::PreconditionerWithUpdate<typename Backend::SysVector,
                                                                   typename Backend::SysVector>
{
    static_assert(std::is_same_v<typename Backend::Scalar, Scalar>);
    static_assert(std::is_same_v<typename Backend::ResComm, ResComm>);

public:
    using SysMatrix = typename Backend::SysMatrix;
    using SysVector = typename Backend::SysVector;
    using ResWork = typename Backend::ResWork;
    using WellWork = typename Backend::WellWork;

    static constexpr bool isGpu = Backend::isGpu;
    static constexpr bool isParallel = Backend::isParallel;

    using ResFlexibleSolverType = typename Backend::ResSolver;
    using WellOperator = Dune::MatrixAdapter<WWMatrix<Scalar>, WellVector<Scalar>, WellVector<Scalar>>;
    using WellFlexibleSolverType = Dune::FlexibleSolver<WellOperator>;

    static constexpr auto _0 = Dune::Indices::_0;
    static constexpr auto _1 = Dune::Indices::_1;

    // Sequential constructor (enabled only for non-parallel specializations).
    SystemPreconditioner(const SysMatrix& S,
                         const std::function<SysVector()>& weightsCalculator,
                         int pressureIndex,
                         const Opm::PropertyTree& prm)
        requires(!isParallel)
        : S_(S)
        , pressureIndex_(pressureIndex)
    {
        initSubSolvers(prm, weightsCalculator);
        initWorkVectors();
    }

    // Parallel constructor (enabled only for parallel specializations).
    SystemPreconditioner(const SysMatrix& S,
                         const std::function<SysVector()>& weightsCalculator,
                         int pressureIndex,
                         const Opm::PropertyTree& prm,
                         const ResComm& resComm)
        requires(isParallel)
        : S_(S)
        , resComm_(&resComm)
        , pressureIndex_(pressureIndex)
    {
        initSubSolvers(prm, weightsCalculator);
        initWorkVectors();
    }

    void pre(SysVector&, SysVector&) override
    {
    }

    void post(SysVector&) override
    {
    }

    Dune::SolverCategory::Category category() const override
    {
        if constexpr (isParallel)
            return Dune::SolverCategory::overlapping;
        else
            return Dune::SolverCategory::sequential;
    }

    void update() override
    {
        updatePressureStage();
        Backend::updateResSolver(*resSmoother_);
        updateWellSolver();
    }

    void updateForChangedWellStructure()
    {
        if constexpr (!isGpu) {
            if (cprwStage_) {
                // The coarse system carries one unknown per well, so a changed
                // well structure changes its dimension and pattern.
                weights_ = weightsCalculator_();
                cprwStage_->buildStructure(weights_);
            } else {
                Backend::updateResSolver(*resSolver_);
            }
        } else {
            Backend::updateResSolver(*resSolver_);
        }
        Backend::updateResSolver(*resSmoother_);
        initWellSolver();
        resizeWellWorkVectors();
    }

    bool hasPerfectUpdate() const override
    {
        return Backend::hasPerfectUpdate;
    }

//   System matrix block structure:
//
//       [ A  C ] [ x_res ]   [ resRes ]
//   S = [ B  D ] [ x_well ] = [ wRes  ]
//
//   A = reservoir-reservoir (top-left)
//   C = reservoir-well coupling (top-right)
//   B = well-reservoir coupling (bottom-left)
//   D = well-well (bottom-right)
    void apply(SysVector& v, const SysVector& d) override
    {
        // Extract blocks using the agreed convention
        const auto& A = *S_.A;
        const auto& C = *S_.C;
        const auto& B = *S_.B;
        const auto& D = *S_.D;

        resRes_ = Backend::res(d);
        wRes_ = Backend::well(d);
        Backend::setZero(resSol_);
        Backend::setZero(wSol_);

        // Stage 0 (optional, leading_well_solve): well solve, so that the
        // pressure stage sees a reservoir residual that already includes the
        // effect of the well correction.
        if (leadingWellSolve_) {
            Backend::setZero(dwSol_);
            applyWellSolver(dwSol_, wRes_);
            Backend::add(wSol_, dwSol_);
            // resRes_ -= C * dwSol_
            Backend::mmv(C, dwSol_, resRes_);
            // wRes_ -= D * dwSol_
            Backend::mmv(D, dwSol_, wRes_);
        }

        // Stage 1: pressure solve.  Either reservoir-only CPR, or -- with
        // add_wells -- CPRW on the full system, in which case the stage also
        // produces a correction for the well unknowns.
        applyPressureStage(A, B, C, D);

        // Stage 2: Well solve + reservoir system smoothing
        {
            Backend::setZero(dwSol_);
            applyWellSolver(dwSol_, wRes_);
            Backend::add(wSol_, dwSol_);
            // resRes_ -= C * dwSol_
            Backend::mmv(C, dwSol_, resRes_);
            // wRes_ -= D * dwSol_
            Backend::mmv(D, dwSol_, wRes_);

            Dune::InverseOperatorResult res_result;
            Backend::setZero(dresSol_);
            tmp_resRes_ = resRes_;
            syncResVector(tmp_resRes_);
            resSmoother_->apply(dresSol_, tmp_resRes_, res_result);
            resSol_ += dresSol_;
            // wRes_ -= B * dresSol_
            Backend::mmv(B, dresSol_, wRes_);
        }

        // Stage 3: Final well solve
        {
            Backend::setZero(dwSol_);
            applyWellSolver(dwSol_, wRes_);
            Backend::add(wSol_, dwSol_);
        }

        syncResVector(resSol_);
        Backend::res(v) = resSol_;
        Backend::well(v) = wSol_;
    }

private:
    const SysMatrix& S_;
    const ResComm* resComm_ = nullptr;
    int pressureIndex_ = 0;
    static constexpr int dummyWellPressureIndex = std::numeric_limits<int>::min();
    Opm::PropertyTree wellprm_;
    bool leadingWellSolve_ = false;

    // Only used on the CPU: the GPU reservoir sub-solvers build their own operator.
    std::unique_ptr<typename Backend::ResOperator> rop_;
    std::unique_ptr<WellOperator> wop_;
    std::unique_ptr<ResFlexibleSolverType> resSolver_;
    std::unique_ptr<ResFlexibleSolverType> resSmoother_;
    std::unique_ptr<WellFlexibleSolverType> wellSolver_;

    // per_well_solve: one well sub-solver per diagonal block of D (one per
    // well), each on its own copy of the block, instead of wellSolver_ on the
    // whole of D.  D is block diagonal by well, so this gives the same result
    // for direct and ILU-type well solvers, and the wells can be solved
    // independently.
    struct PerWellSolver {
        std::size_t firstBlock = 0;
        std::unique_ptr<WWMatrix<Scalar>> D;
        std::unique_ptr<WellOperator> op;
        std::unique_ptr<WellFlexibleSolverType> solver;
        WellVector<Scalar> rhs;
        WellVector<Scalar> sol;
    };
    bool perWellSolve_ = false;
    std::vector<PerWellSolver> perWellSolvers_;

    // Non-null when the pressure stage includes the well unknowns (CPRW).
    // Then resSolver_ is not built and stage 1 goes through cprwStage_.
    // CPU only.
    using CprwStage = SystemCprwPressureStage<Scalar, ResComm>;
    std::unique_ptr<CprwStage> cprwStage_;
    std::function<SysVector()> weightsCalculator_;
    SysVector weights_;

    WellWork wSol_;
    ResWork resSol_;
    ResWork dresSol_;
    WellWork dwSol_;
    ResWork tmp_resRes_;
    WellWork tmp_wRes_;
    ResWork resRes_;
    WellWork wRes_;

    // GPU backend only.  wellSolveOnDevice_ is false for umfpack, which runs
    // on the CPU on host-side copies of the well right-hand side and
    // correction; otherwise deviceWell_ holds the device well sub-solver.
    // The host copies are also used when cyclic_reduction falls back to the
    // host.
    bool wellSolveOnDevice_ = false;
    detail::DeviceWellSolve<Backend> deviceWell_;
    ConditionalStorage<isGpu, WellVector<Scalar>> hostWRes_;
    ConditionalStorage<isGpu, WellVector<Scalar>> hostDwSol_;

    template <class MatA, class MatB, class MatC, class MatD>
    void applyPressureStage(const MatA& A, const MatB& B, const MatC& C, const MatD& D)
    {
        if constexpr (!isGpu) {
            if (cprwStage_) {
                dresSol_ = 0.0;
                dwSol_ = 0.0;
                tmp_resRes_ = resRes_;
                syncResVector(tmp_resRes_);
                cprwStage_->apply(tmp_resRes_, wRes_, weights_, dresSol_, dwSol_);
                resSol_ += dresSol_;
                // resRes_ -= A * dresSol_
                A.mmv(dresSol_, resRes_);
                // wRes_ -= B * dresSol_
                B.mmv(dresSol_, wRes_);
                if (cprwStage_->prolongatesWellPressure()) {
                    wSol_ += dwSol_;
                    // resRes_ -= C * dwSol_ ;  wRes_ -= D * dwSol_
                    C.mmv(dwSol_, resRes_);
                    D.mmv(dwSol_, wRes_);
                }
                return;
            }
        }

        Dune::InverseOperatorResult res_result;
        Backend::setZero(dresSol_);
        tmp_resRes_ = resRes_;
        syncResVector(tmp_resRes_);
        resSolver_->apply(dresSol_, tmp_resRes_, res_result);
        resSol_ += dresSol_;
        // resRes_ -= A * dresSol_
        Backend::mmv(A, dresSol_, resRes_);
        // wRes_ -= B * dresSol_
        Backend::mmv(B, dresSol_, wRes_);
    }

    void updatePressureStage()
    {
        if constexpr (!isGpu) {
            if (cprwStage_) {
                weights_ = weightsCalculator_();
                cprwStage_->update(weights_);
                return;
            }
        }
        Backend::updateResSolver(*resSolver_);
    }

    // Solve with the well sub-solver.  The solver may modify its right-hand
    // side, so it always works on a copy.
    void applyWellSolver(WellWork& sol, const WellWork& rhs)
    {
        if constexpr (isGpu) {
            if (wellSolveOnDevice_ && !deviceWell_.hostFallback) {
                // No solver means no open wells.
                if (deviceWell_.cr) {
                    deviceWell_.cr->apply(rhs, sol);
                } else if (deviceWell_.solver) {
                    Dune::InverseOperatorResult well_result;
                    Backend::permuteWellRhs(deviceWell_.system, rhs, tmp_wRes_);
                    deviceWell_.solver->apply(sol, tmp_wRes_, well_result);
                }
                return;
            }
            if (hostWRes_->size() == 0) {
                return;
            }
            rhs.copyToHost(*hostWRes_);
            *hostDwSol_ = 0.0;
            solveWellSystem(*hostDwSol_, *hostWRes_);
            sol.copyFromHost(*hostDwSol_);
        } else {
            tmp_wRes_ = rhs;
            solveWellSystem(sol, tmp_wRes_);
        }
    }

    // Host-side well solve, on the whole of D or well by well.  sol must be
    // zero on entry; rhs may be overwritten.
    void solveWellSystem(WellVector<Scalar>& sol, WellVector<Scalar>& rhs)
    {
        Dune::InverseOperatorResult well_result;
        if (!perWellSolve_) {
            wellSolver_->apply(sol, rhs, well_result);
            return;
        }
        for (auto& well : perWellSolvers_) {
            for (std::size_t i = 0; i < well.rhs.size(); ++i) {
                well.rhs[i] = rhs[well.firstBlock + i];
            }
            well.sol = 0.0;
            well.solver->apply(well.sol, well.rhs, well_result);
            for (std::size_t i = 0; i < well.sol.size(); ++i) {
                sol[well.firstBlock + i] = well.sol[i];
            }
        }
    }

    void syncResVector(ResWork& v)
    {
        if constexpr (isParallel) {
            resComm_->copyOwnerToAll(v, v);
        }
    }

    void initWellSolver()
    {
        if constexpr (isGpu) {
            if (wellSolveOnDevice_) {
                deviceWell_.solver.reset();
                deviceWell_.cr.reset();
                deviceWell_.hostFallback = false;
                const auto& D = Backend::cpuWellMatrix(S_);
                if (D.N() == 0) {
                    return;
                }
                if (useCyclicReduction()) {
                    deviceWell_.cr = std::make_unique<typename Backend::WellCyclicReduction>(D);
                    if (deviceWell_.cr->isSupported()) {
                        factorizeCyclicReduction();
                    } else {
                        startHostWellFallback(deviceWell_.cr->unsupportedReason());
                    }
                    return;
                }
                Backend::setWellSystem(deviceWell_.system, D, /*newStructure=*/true);
                deviceWell_.solver = std::make_unique<typename Backend::WellSolver>(
                    *deviceWell_.system.gpuPD,
                    /*parallel=*/false,
                    wellprm_,
                    /*pressureIndex=*/0,
                    std::function<WellWork()>(),
                    /*forceSerial=*/true,
                    /*comm=*/nullptr);
                return;
            }
        }
        const auto& D = Backend::cpuWellMatrix(S_);
        std::function<WellVector<Scalar>()> weightsCalculatorWell;
        if (!perWellSolve_) {
            wop_ = std::make_unique<WellOperator>(D);
            wellSolver_ = std::make_unique<WellFlexibleSolverType>(
                *wop_, wellprm_, weightsCalculatorWell, dummyWellPressureIndex);
            return;
        }

        const auto offsets = diagonalBlockOffsets(D);
        perWellSolvers_.clear();
        perWellSolvers_.reserve(offsets.empty() ? 0 : offsets.size() - 1);
        for (std::size_t k = 0; k + 1 < offsets.size(); ++k) {
            PerWellSolver well;
            well.firstBlock = offsets[k];
            well.D = copyDiagonalBlock(D, offsets[k], offsets[k + 1]);
            well.op = std::make_unique<WellOperator>(*well.D);
            well.solver = std::make_unique<WellFlexibleSolverType>(
                *well.op, wellprm_, weightsCalculatorWell, dummyWellPressureIndex);
            well.rhs.resize(well.D->N());
            well.sol.resize(well.D->N());
            perWellSolvers_.push_back(std::move(well));
        }
    }

    // Copy of the diagonal block of D spanning block rows/columns [first, end).
    static std::unique_ptr<WWMatrix<Scalar>>
    copyDiagonalBlock(const WWMatrix<Scalar>& D, std::size_t first, std::size_t end)
    {
        const std::size_t n = end - first;
        std::size_t nnz = 0;
        for (std::size_t i = first; i < end; ++i) {
            nnz += D[i].size();
        }
        auto block = std::make_unique<WWMatrix<Scalar>>(n, n, nnz, WWMatrix<Scalar>::row_wise);
        for (auto row = block->createbegin(); row != block->createend(); ++row) {
            const auto& srcRow = D[first + row.index()];
            for (auto it = srcRow.begin(); it != srcRow.end(); ++it) {
                row.insert(it.index() - first);
            }
        }
        copyDiagonalBlockValues(D, first, *block);
        return block;
    }

    static void
    copyDiagonalBlockValues(const WWMatrix<Scalar>& D, std::size_t first, WWMatrix<Scalar>& block)
    {
        for (std::size_t i = 0; i < block.N(); ++i) {
            auto dst = block[i].begin();
            for (auto src = D[first + i].begin(); src != D[first + i].end(); ++src, ++dst) {
                *dst = *src;
            }
        }
    }

    // New values in D, same structure.
    void updateWellSolver()
    {
        if constexpr (isGpu) {
            if (wellSolveOnDevice_) {
                if (deviceWell_.cr) {
                    if (deviceWell_.cr->isSupported()) {
                        factorizeCyclicReduction();
                    } else {
                        wellSolver_->preconditioner().update();
                    }
                } else if (deviceWell_.solver) {
                    Backend::setWellSystem(
                        deviceWell_.system, Backend::cpuWellMatrix(S_), /*newStructure=*/false);
                    deviceWell_.solver->update();
                }
                return;
            }
        }
        if (!perWellSolve_) {
            wellSolver_->preconditioner().update();
            return;
        }
        const auto& D = Backend::cpuWellMatrix(S_);
        for (auto& well : perWellSolvers_) {
            copyDiagonalBlockValues(D, well.firstBlock, *well.D);
            well.solver->preconditioner().update();
        }
    }

    bool useCyclicReduction() const
    {
        return wellprm_.get<std::string>("solver", "bicgstab") == "cyclic_reduction";
    }

    // Factorize the current D for the cyclic reduction, or solve it on the
    // host if a pivot block is singular.  GPU backend only.
    void factorizeCyclicReduction()
    {
        if constexpr (isGpu) {
            if (deviceWell_.cr->factorize(Backend::cpuWellMatrix(S_))) {
                if (deviceWell_.hostFallback) {
                    OpmLog::info("system_cpr: the well solve is back on the GPU (cyclic reduction).");
                }
                deviceWell_.hostFallback = false;
            } else {
                startHostWellFallback("a pivot block of the cyclic reduction is singular");
            }
        }
    }

    // Solve the wells with umfpack on the host until the cyclic reduction can
    // take over again.  Builds (and so factorizes) the host solver for the
    // current D.  GPU backend only.
    void startHostWellFallback(const std::string& reason)
    {
        if constexpr (isGpu) {
            if (!deviceWell_.hostFallback) {
                OpmLog::warning("system_cpr: the well solve runs on the CPU (umfpack) because "
                                + reason + ".");
            }
            deviceWell_.hostFallback = true;
            const auto& D = Backend::cpuWellMatrix(S_);
            Opm::PropertyTree prm;
            prm.put("solver", std::string("umfpack"));
            wop_ = std::make_unique<WellOperator>(D);
            wellSolver_ = std::make_unique<WellFlexibleSolverType>(
                *wop_, prm, std::function<WellVector<Scalar>()>(), dummyWellPressureIndex);
            hostWRes_->resize(D.N());
            hostDwSol_->resize(D.N());
        }
    }

    // The device well solve is either cyclic_reduction or stationary with the
    // GPU ilu0: flexgmres is not available on the GPU, and only the GPU ilu0
    // (block ILU0 from cuSPARSE/hipSPARSE) handles the 4x4 well blocks.
    static void checkDeviceWellSolver(const Opm::PropertyTree& wellprm)
    {
        const auto solver = wellprm.get<std::string>("solver", "bicgstab");
        if (solver == "cyclic_reduction") {
            return;
        }
        if (solver != "preconditioner2inverseoperator" && solver != "loopsolver") {
            OPM_THROW(std::invalid_argument,
                      "With --linear-solver-accelerator=gpu, system_cpr solves the wells on the "
                      "GPU, which needs a direct or stationary well solver: "
                      "'preconditioner.well_solver.solver' must be 'cyclic_reduction', "
                      "'preconditioner2inverseoperator' or 'loopsolver' (it is '"
                          + solver + "'), or 'umfpack' to solve the wells on the CPU.");
        }
        const auto prec = wellprm.get<std::string>("preconditioner.type", "");
        if (prec != "ilu0") {
            OPM_THROW(std::invalid_argument,
                      "With --linear-solver-accelerator=gpu, "
                      "'preconditioner.well_solver.preconditioner.type' must be 'ilu0' (it is '"
                          + prec + "'): the well matrix has 4x4 blocks, which the other GPU "
                          "preconditioners do not support.");
        }
    }

    void initSubSolvers(const Opm::PropertyTree& prm,
                        const std::function<SysVector()>& weightsCalculator)
    {
        auto resprm = prm.get_child("reservoir_solver");
        auto resprmsmoother = prm.get_child("reservoir_smoother");
        wellprm_ = prm.get_child("well_solver");
        perWellSolve_ = prm.get("per_well_solve", false);
        if constexpr (isGpu) {
            wellSolveOnDevice_ = wellprm_.get<std::string>("solver", "bicgstab") != "umfpack";
            if (wellSolveOnDevice_) {
                checkDeviceWellSolver(wellprm_);
                if (perWellSolve_) {
                    OPM_THROW(std::invalid_argument,
                              "system_cpr: 'preconditioner.per_well_solve' is not implemented "
                              "for the GPU well solve; use 'well_solver.solver' = 'umfpack' "
                              "(wells solved on the CPU) or per_well_solve = false.");
                }
            }
        } else if (useCyclicReduction()) {
            OPM_THROW(std::invalid_argument,
                      "The well solver 'cyclic_reduction' of system_cpr needs "
                      "--linear-solver-accelerator=gpu; use 'umfpack' on the CPU.");
        }
        leadingWellSolve_ = prm.get("leading_well_solve", false);

        // add_wells is the same switch the classic CPR/CPRW pair uses: it
        // promotes the pressure stage from reservoir-only CPR to CPRW over the
        // full (reservoir, well) system.
        const bool addWells = resprm.get("preconditioner.add_wells", false);

        // The weights arrive from the outer layer for the whole system; the
        // reservoir-only sub-solvers want just their own part of them.
        std::function<ResWork()> resWeightCalc;
        if (weightsCalculator) {
            resWeightCalc
                = [weightsCalculator]() { return ResWork(Backend::res(weightsCalculator())); };
        }

        if constexpr (isGpu) {
            if (addWells) {
                OPM_THROW(std::invalid_argument,
                          "The CPRW pressure stage (add_wells) of system_cpr is not "
                          "supported with --linear-solver-accelerator=gpu.");
            }
            // The GPU wrapper builds its own operator around the reservoir matrix.
            resSmoother_ = std::make_unique<ResFlexibleSolverType>(*S_.A,
                                                                   /*parallel=*/false,
                                                                   resprmsmoother,
                                                                   pressureIndex_,
                                                                   resWeightCalc,
                                                                   /*forceSerial=*/true,
                                                                   /*comm=*/nullptr);
            resSolver_ = std::make_unique<ResFlexibleSolverType>(*S_.A,
                                                                 /*parallel=*/false,
                                                                 resprm,
                                                                 pressureIndex_,
                                                                 resWeightCalc,
                                                                 /*forceSerial=*/true,
                                                                 /*comm=*/nullptr);
        } else {
            if constexpr (isParallel) {
                rop_ = std::make_unique<typename Backend::ResOperator>(*S_.A, *resComm_);
                resSmoother_ = std::make_unique<ResFlexibleSolverType>(
                    *rop_, *resComm_, resprmsmoother, resWeightCalc, pressureIndex_);
            } else {
                rop_ = std::make_unique<typename Backend::ResOperator>(*S_.A);
                resSmoother_ = std::make_unique<ResFlexibleSolverType>(
                    *rop_, resprmsmoother, resWeightCalc, pressureIndex_);
            }

            if (addWells) {
                if (!weightsCalculator) {
                    OPM_THROW(
                        std::invalid_argument,
                        "The CPRW pressure stage (add_wells) needs a weights calculator, but "
                        "none was configured. Set reservoir_solver.preconditioner.weight_type.");
                }
                weightsCalculator_ = weightsCalculator;
                weights_ = weightsCalculator_();

                auto coarseprm = resprm.get_child_optional("preconditioner.coarsesolver")
                    ? resprm.get_child("preconditioner.coarsesolver")
                    : PropertyTree();
                const auto wellTransfer = wellTransferFromString(
                    // Same default as setupPropertyTree ships, so a JSON that omits
                    // the key gets the same preconditioner as the built-in setup.
                    prm.get("well_transfer", std::string {"classic"}));
                const auto diagonal = wellCoarseDiagonalFromString(
                    prm.get("well_coarse_diagonal", std::string {"contract_d"}));
                cprwStage_ = std::make_unique<CprwStage>(S_,
                                                         coarseprm,
                                                         pressureIndex_,
                                                         wellTransfer,
                                                         resComm_,
                                                         diagonal,
                                                         prm.get("verbosity", 0));
                cprwStage_->buildStructure(weights_);
            } else {
                if constexpr (isParallel) {
                    resSolver_ = std::make_unique<ResFlexibleSolverType>(
                        *rop_, *resComm_, resprm, resWeightCalc, pressureIndex_);
                } else {
                    resSolver_ = std::make_unique<ResFlexibleSolverType>(
                        *rop_, resprm, resWeightCalc, pressureIndex_);
                }
            }
        }

        initWellSolver();
    }

    void initWorkVectors()
    {
        resizeReservoirWorkVectors();
        resizeWellWorkVectors();
    }

    void resizeReservoirWorkVectors()
    {
        const auto numRes = S_.A->N();
        Backend::resize(resSol_, numRes, numResDofs);
        Backend::resize(dresSol_, numRes, numResDofs);
        Backend::resize(tmp_resRes_, numRes, numResDofs);
        Backend::resize(resRes_, numRes, numResDofs);
    }

    void resizeWellWorkVectors()
    {
        const auto numWell = Backend::cpuWellMatrix(S_).N();
        Backend::resize(wSol_, numWell, numWellDofs);
        Backend::resize(dwSol_, numWell, numWellDofs);
        Backend::resize(tmp_wRes_, numWell, numWellDofs);
        Backend::resize(wRes_, numWell, numWellDofs);
        if constexpr (isGpu) {
            if (!wellSolveOnDevice_ || deviceWell_.hostFallback) {
                hostWRes_->resize(numWell);
                hostDwSol_->resize(numWell);
            }
        }
    }
};

} // namespace Opm

#endif // OPM_SYSTEMPRECONDITIONER_HEADER_INCLUDED
