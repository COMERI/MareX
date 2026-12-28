/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/EquationSystem.h"

#include "algorithm/SolverAlgDriver.h"
#include "boundary_data/BoundaryData.h"
#include "env/MareXEnv.h"
#include "linear_system/LinearSolver.h"
#include "linear_system/LinearSystem.h"
#include "simulation/Realm.h"

#include <Teuchos_DefaultMpiComm.hpp>

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/FieldBLAS.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <stk_util/parallel/ParallelReduce.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <ostream>
#include <utility>

namespace mare{

EquationSystem::EquationSystem(
  Realm& realm,
  const EquationSystemOptions& options)
  : realm_(realm),
    options_(options)
{
}

EquationSystem::~EquationSystem() = default;

void
EquationSystem::add_boundary_data(std::unique_ptr<BoundaryData> data)
{
  boundaryData_.push_back(std::move(data));
}

void
EquationSystem::populate_boundary_data(const double time)
{
  for (const auto& data : boundaryData_) {
    data->execute(time);
  }
}

void
EquationSystem::pre_timestep_work(const double time)
{
  for (const auto& data : boundaryData_) {
    if (data->time_dependent()) {
      data->execute(time);
    }
  }
}

void
EquationSystem::register_open_bc_fields(
  stk::mesh::Part& /*part*/,
  const OpenBoundaryConditionOptions& /*bc*/)
{
}

void
EquationSystem::register_open_bc(
  stk::mesh::Part* /*part*/,
  const OpenBoundaryConditionOptions& /*bc*/)
{
}

void
EquationSystem::register_inflow_bc_fields(
  stk::mesh::Part& /*part*/,
  const InflowBoundaryConditionOptions& /*bc*/)
{
}

void
EquationSystem::register_inflow_bc(
  stk::mesh::Part* /*part*/,
  const InflowBoundaryConditionOptions& /*bc*/)
{
}

void
EquationSystem::register_symmetry_bc_fields(
  stk::mesh::Part& /*part*/,
  const SymmetryBoundaryConditionOptions& /*bc*/)
{
}

void
EquationSystem::register_symmetry_bc(
  stk::mesh::Part* /*part*/,
  const SymmetryBoundaryConditionOptions& /*bc*/)
{
}

void
EquationSystem::register_solution(
  const std::string& dofName,
  stk::mesh::Field<double>& solution,
  stk::mesh::Field<double>& increment,
  const stk::mesh::PartVector& parts,
  const int numDof)
{
  dofName_ = dofName;
  numDof_ = numDof;
  solution_ = &solution;
  increment_ = &increment;
  localIds_ = &realm_.meta().declare_field<int>(
    stk::topology::NODE_RANK, dofName + "_local_ids");
  for (stk::mesh::Part* part : parts) {
    stk::mesh::put_field_on_mesh(*localIds_, *part, 2, nullptr);
  }
}

void
EquationSystem::initialize_linear_system()
{
  Teuchos::RCP<const Teuchos::Comm<int>> comm =
    Teuchos::rcp(new Teuchos::MpiComm<int>(realm_.bulk().parallel()));

  linsys_ =
    std::make_unique<LinearSystem>(realm_.bulk(), *localIds_, comm, numDof_);
  linsys_->register_nodes(stk::mesh::selectField(*localIds_));

  driver_ = std::make_unique<SolverAlgDriver>(realm_.bulk(), *linsys_);
}

void
EquationSystem::initialize_connectivity()
{
  driver_->initialize_connectivity();

  const LinearSolverOptions& solver = realm_.linear_solver(dofName_);
  linsolver_ = std::make_unique<LinearSolver>(solver);

  // MueLu aggregation and repartitioning use the owned-node coordinates; the
  // mesh does not move, so they are copied once.
  if (solver.useMueLu) {
    const unsigned numDim = realm_.bulk().mesh_meta_data().spatial_dimension();
    Teuchos::RCP<LinearSystem::MultiVector> coordinates =
      Teuchos::rcp(new LinearSystem::MultiVector(linsys_->owned_node_map(), numDim));
    linsys_->copy_stk_to_tpetra(realm_.coordinates(), *coordinates);
    linsolver_->set_coordinates(coordinates);
  }

  report_preconditioner_update(MareXEnv::self().marexOutputP0());
}

void
EquationSystem::report_preconditioner_update(std::ostream& log) const
{
  const LinearSolverOptions& solver = realm_.linear_solver(dofName_);
  log << "  " << name() << " preconditioner " << solver.preconditioner << ":"
      << std::endl;

  if (solver.preconditionerUpdate == PreconditionerUpdate::Keep) {
    log << "    keep: built from the first matrix and used unchanged by every"
        << " later solve." << std::endl
        << "    Valid while the matrix connectivity and entries do not change"
        << " (fixed mesh and"
        << " coefficients, e.g. continuity, linear heat conduction);" << std::endl
        << "    if either changes, iterations grow or the solve fails to"
        << " converge." << std::endl;
  }
  else if (solver.preconditionerUpdate == PreconditionerUpdate::Reuse) {
    log << "    reuse: structure from the first matrix kept ("
        << (solver.useMueLu
              ? "aggregates and transfers, reuse: type RP unless " +
                  solver.mueluXmlFile + " sets it"
              : "initialize()")
        << ")," << std::endl
        << "    values recomputed from each new matrix ("
        << (solver.useMueLu ? "coarse operators and smoothers" : "compute()")
        << "). Valid while the matrix connectivity does not change; entries"
        << " may." << std::endl;
  }
  else {
    log << "    recompute: built anew from every matrix; valid for any change"
        << " in matrix connectivity or entries,"
        << " at the full setup cost each solve." << std::endl;
  }
}

void
EquationSystem::solve_and_update()
{
  for (int k = 0; k < options_.maxIterations; ++k) {
    if (!assemble_and_solve(k)) {
      break;
    }
  }
}

bool
EquationSystem::assemble_and_solve(const int k)
{
  std::ostream& log = MareXEnv::self().marexOutputP0();

  // Assemble the residual at the current solution.
  Kokkos::Timer timer;
  driver_->execute();
  timeAssemble_ += timer.seconds();

  // RMS residual: the 2-norm divided by the square root of the global rows.
  Teuchos::Array<double> residualNorm(1);
  linsys_->rhs()->norm2(residualNorm());
  residualNorm[0] /= std::sqrt(
    static_cast<double>(linsys_->owned_map()->getGlobalNumElements()));

  if (k == 0) {
    firstResidualNorm_ = residualNorm[0];
  }

  // Residual relative to the step's first iteration; for the log only.
  const double scaledResidualNorm = residualNorm[0]
    / std::max(std::numeric_limits<double>::min(), firstResidualNorm_);

  // Converged: no solve. The first iteration always solves, so every step
  // updates against the true residual.
  if (k > 0 && residualNorm[0] < options_.convergenceTolerance) {
    log << "  " << name() << " iteration " << k + 1 << ": |R| "
        << std::scientific << std::setprecision(4) << residualNorm[0]
        << ", scaled " << scaledResidualNorm << ", converged" << std::endl;
    return false;
  }

  // Solve for the increment, starting from zero.
  LinearSystem::MultiVector x(linsys_->owned_map(), 1);
  int numIterations = 0;
  timer.reset();
  const bool converged =
    linsolver_->solve(*linsys_, x, numIterations);
  Kokkos::fence();
  timeSolve_ += timer.seconds();

  log << "  " << name() << " iteration " << k + 1 << ": |R| "
      << std::scientific << std::setprecision(4) << residualNorm[0]
      << ", scaled " << scaledResidualNorm << ", linear its " << numIterations
      << (converged ? "" : " (linear solve not converged)") << std::endl;

  // solution += increment, on the device.
  linsys_->copy_tpetra_to_stk(x, *increment_);
  stk::mesh::field_axpy<stk::ngp::DeviceSpace>(
    1.0, *increment_, *solution_, stk::mesh::selectField(*solution_));

  return true;
}

void
EquationSystem::dump_timers(std::ostream& log) const
{
  const stk::ParallelMachine comm = realm_.bulk().parallel();
  const int numRanks = realm_.bulk().parallel_size();

  const std::pair<const char*, double> timers[] = {
    {"solve_and_update", timeSolveAndUpdate_},
    {"assemble", timeAssemble_},
    {"  execute", driver_->time_execute()},
    {"  load_complete", driver_->time_load_complete()},
    {"solve", timeSolve_},
    {"misc", timeMisc_}};

  log << "  " << name() << " (s)           min          avg          max"
      << std::endl;
  for (const auto& [label, local] : timers) {
    double minTime = 0.0, maxTime = 0.0, sumTime = 0.0;
    stk::all_reduce_min(comm, &local, &minTime, 1);
    stk::all_reduce_max(comm, &local, &maxTime, 1);
    stk::all_reduce_sum(comm, &local, &sumTime, 1);
    log << "    " << std::left << std::setw(18) << label << std::right
        << std::scientific << std::setprecision(4)
        << std::setw(13) << minTime << std::setw(13) << sumTime / numRanks
        << std::setw(13) << maxTime << std::endl;
  }
}

} // namespace mare
