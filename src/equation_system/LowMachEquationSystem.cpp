/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/LowMachEquationSystem.h"

#include "equation_system/MomentumEquationSystem.h"

#include <Kokkos_Core.hpp>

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
}

LowMachEquationSystem::~LowMachEquationSystem() = default;

void
LowMachEquationSystem::register_nodal_fields(const stk::mesh::PartVector& parts)
{
  momentum_->register_nodal_fields(parts);
}

void
LowMachEquationSystem::register_wall_bc_fields(
  stk::mesh::Part& part,
  const WallBoundaryConditionOptions& bc)
{
  momentum_->register_wall_bc_fields(part, bc);
}

void
LowMachEquationSystem::register_open_bc_fields(
  stk::mesh::Part& part,
  const OpenBoundaryConditionOptions& bc)
{
  momentum_->register_open_bc_fields(part, bc);
}

void
LowMachEquationSystem::initialize_linear_system()
{
  momentum_->initialize_linear_system();
}

void
LowMachEquationSystem::register_interior_algorithm(stk::mesh::Part* part)
{
  momentum_->register_interior_algorithm(part);
}

void
LowMachEquationSystem::register_wall_bc(
  stk::mesh::Part* part,
  const WallBoundaryConditionOptions& bc)
{
  momentum_->register_wall_bc(part, bc);
}

void
LowMachEquationSystem::register_open_bc(
  stk::mesh::Part* part,
  const OpenBoundaryConditionOptions& bc)
{
  momentum_->register_open_bc(part, bc);
}

void
LowMachEquationSystem::populate_boundary_data(const double time)
{
  momentum_->populate_boundary_data(time);
}

void
LowMachEquationSystem::initialize_connectivity()
{
  momentum_->initialize_connectivity();
}

void
LowMachEquationSystem::pre_timestep_work(const double time)
{
  momentum_->pre_timestep_work(time);
}

void
LowMachEquationSystem::solve_and_update()
{
  Kokkos::Timer timer;
  momentum_->solve_and_update();
  Kokkos::fence();
  momentum_->add_time_solve_and_update(timer.seconds());
}

double
LowMachEquationSystem::provide_norm() const
{
  return momentum_->provide_norm();
}

void
LowMachEquationSystem::dump_timers(std::ostream& log) const
{
  momentum_->dump_timers(log);
}

} // namespace mare
