/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/LowMachEquationSystem.h"

#include "equation_system/ContinuityEquationSystem.h"
#include "equation_system/MomentumEquationSystem.h"
#include "simulation/Realm.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/FieldBLAS.hpp>

#include <ostream>

namespace mare{

LowMachEquationSystem::LowMachEquationSystem(
  Realm& realm,
  const EquationSystemOptions& options)
  : EquationSystem(realm, options)
{
  // The systems share the container's iteration controls.
  EquationSystemOptions momentumOptions = options;
  momentumOptions.name = "MomentumEQS";
  momentum_ = std::make_unique<MomentumEquationSystem>(realm, momentumOptions);

  EquationSystemOptions continuityOptions = options;
  continuityOptions.name = "ContinuityEQS";
  continuity_ =
    std::make_unique<ContinuityEquationSystem>(realm, continuityOptions);
}

LowMachEquationSystem::~LowMachEquationSystem() = default;

void
LowMachEquationSystem::register_nodal_fields(const stk::mesh::PartVector& parts)
{
  momentum_->register_nodal_fields(parts);
  continuity_->register_nodal_fields(parts);
}

void
LowMachEquationSystem::register_wall_bc_fields(
  stk::mesh::Part& part,
  const WallBoundaryConditionOptions& bc)
{
  momentum_->register_wall_bc_fields(part, bc);
  continuity_->register_wall_bc_fields(part, bc);
}

void
LowMachEquationSystem::register_open_bc_fields(
  stk::mesh::Part& part,
  const OpenBoundaryConditionOptions& bc)
{
  momentum_->register_open_bc_fields(part, bc);
  continuity_->register_open_bc_fields(part, bc);
}

void
LowMachEquationSystem::initialize_linear_system()
{
  momentum_->initialize_linear_system();
  continuity_->initialize_linear_system();
}

void
LowMachEquationSystem::register_interior_algorithm(stk::mesh::Part* part)
{
  momentum_->register_interior_algorithm(part);
  continuity_->register_interior_algorithm(part);
}

void
LowMachEquationSystem::register_wall_bc(
  stk::mesh::Part* part,
  const WallBoundaryConditionOptions& bc)
{
  momentum_->register_wall_bc(part, bc);
  continuity_->register_wall_bc(part, bc);
}

void
LowMachEquationSystem::register_open_bc(
  stk::mesh::Part* part,
  const OpenBoundaryConditionOptions& bc)
{
  momentum_->register_open_bc(part, bc);
  continuity_->register_open_bc(part, bc);
}

void
LowMachEquationSystem::populate_boundary_data(const double time)
{
  momentum_->populate_boundary_data(time);
  continuity_->populate_boundary_data(time);
}

void
LowMachEquationSystem::initialize_connectivity()
{
  momentum_->initialize_connectivity();
  continuity_->initialize_connectivity();
}

void
LowMachEquationSystem::pre_timestep_work(const double time)
{
  momentum_->pre_timestep_work(time);
  continuity_->pre_timestep_work(time);
}

void
LowMachEquationSystem::solve_and_update()
{
  // The pressure gradient of the initial state and the lagged fields, before
  // the first iteration.
  if (isInit_) {
    continuity_->compute_projected_nodal_gradient();
    copy_lagged();
    isInit_ = false;
  }

  const double tau = realm_.time_step();

  for (int k = 0; k < options_.maxIterations; ++k) {

    // Momentum with the mass flow of the lagged velocity and G p.
    Kokkos::Timer timer;
    const bool momentumSolved = momentum_->assemble_and_solve(k);
    Kokkos::fence();
    momentum_->add_time_solve_and_update(timer.seconds());

    // Continuity with the new velocity and the current G p.
    timer.reset();
    const bool continuitySolved = continuity_->assemble_and_solve(k);
    Kokkos::fence();
    continuity_->add_time_solve_and_update(timer.seconds());

    // Both converged at the current state: the step is complete.
    if (!momentumSolved && !continuitySolved) {
      break;
    }

    // Lagged fields, then the new G p and the projected velocity.
    timer.reset();
    copy_lagged();
    continuity_->compute_projected_nodal_gradient();
    momentum_->project_nodal_velocity(
      continuity_->dpdx(), continuity_->dpdx_lagged(), tau);
    Kokkos::fence();
    momentum_->add_time_solve_and_update(timer.seconds());
  }
}

void
LowMachEquationSystem::copy_lagged()
{
  // The velocity and G p of the mass flow continuity just satisfied; the
  // momentum mass flow is rebuilt from them, and the projection subtracts
  // the lagged G p.
  stk::mesh::field_copy<stk::ngp::DeviceSpace>(
    momentum_->velocity(),
    momentum_->velocity_lagged(),
    stk::mesh::selectField(momentum_->velocity()),
    stk::ngp::ExecSpace());

  stk::mesh::field_copy<stk::ngp::DeviceSpace>(
    continuity_->dpdx(),
    continuity_->dpdx_lagged(),
    stk::mesh::selectField(continuity_->dpdx()),
    stk::ngp::ExecSpace());
}

double
LowMachEquationSystem::provide_norm() const
{
  return 0.5 * (momentum_->provide_norm() + continuity_->provide_norm());
}

void
LowMachEquationSystem::dump_timers(std::ostream& log) const
{
  momentum_->dump_timers(log);
  continuity_->dump_timers(log);
}

} // namespace mare
