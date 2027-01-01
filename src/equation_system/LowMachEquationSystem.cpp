/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/LowMachEquationSystem.h"

#include "env/MareXEnv.h"
#include "equation_system/ContinuityEquationSystem.h"
#include "equation_system/MomentumEquationSystem.h"
#include "post_processing/ComputeCourantReynoldsScsElemAlg.h"
#include "simulation/Realm.h"
#include "simulation/TimeState.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/FieldBLAS.hpp>

#include <algorithm>
#include <iomanip>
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

  // One value per element.
  stk::mesh::MetaData& meta = realm_.meta();
  elementCourant_ =
    &meta.declare_field<double>(stk::topology::ELEM_RANK, "element_courant");
  elementReynolds_ =
    &meta.declare_field<double>(stk::topology::ELEM_RANK, "element_reynolds");
  for (stk::mesh::Part* part : parts) {
    stk::mesh::put_field_on_mesh(*elementCourant_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*elementReynolds_, *part, nullptr);
  }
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
LowMachEquationSystem::register_inflow_bc_fields(
  stk::mesh::Part& part,
  const InflowBoundaryConditionOptions& bc)
{
  momentum_->register_inflow_bc_fields(part, bc);
  continuity_->register_inflow_bc_fields(part, bc);
}

void
LowMachEquationSystem::register_symmetry_bc_fields(
  stk::mesh::Part& part,
  const SymmetryBoundaryConditionOptions& bc)
{
  momentum_->register_symmetry_bc_fields(part, bc);
  continuity_->register_symmetry_bc_fields(part, bc);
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

  if (courantReynolds_) {
    courantReynolds_->add_part(part);
  }
  else {
    courantReynolds_ = std::make_unique<ComputeCourantReynoldsScsElemAlg>(
      realm_.bulk(), part, realm_.coordinates(), momentum_->velocity(),
      momentum_->density(), momentum_->viscosity(), *elementCourant_,
      *elementReynolds_, realm_.time_state());
  }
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
LowMachEquationSystem::register_inflow_bc(
  stk::mesh::Part* part,
  const InflowBoundaryConditionOptions& bc)
{
  momentum_->register_inflow_bc(part, bc);
  continuity_->register_inflow_bc(part, bc);
}

void
LowMachEquationSystem::register_symmetry_bc(
  stk::mesh::Part* part,
  const SymmetryBoundaryConditionOptions& bc)
{
  momentum_->register_symmetry_bc(part, bc);
  continuity_->register_symmetry_bc(part, bc);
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
LowMachEquationSystem::initial_work()
{
  compute_courant_reynolds();
}

void
LowMachEquationSystem::pre_timestep_work(const double time)
{
  compute_courant_reynolds();

  momentum_->pre_timestep_work(time);
  continuity_->pre_timestep_work(time);
}

void
LowMachEquationSystem::solve_and_update()
{
  const double tau = realm_.time_state().timeStep;

  // G p of the initial pressure and the lagged fields, once.
  if (isInit_) {
    continuity_->compute_projected_nodal_gradient();
    copy_lagged();
    isInit_ = false;
  }

  for (int k = 0; k < options_.maxIterations; ++k) {

    MareXEnv::self().marexOutputP0()
      << " " << k + 1 << "/" << options_.maxIterations
      << std::setw(15) << std::right << name() << std::endl;

    // Momentum with the mass flow of the lagged velocity and G p.
    Kokkos::Timer timer;
    const bool momentumSolved = momentum_->assemble_and_solve();
    Kokkos::fence();
    momentum_->add_time_solve_and_update(timer.seconds());

    // Continuity with the new velocity and the current G p, unless the
    // pressure is prescribed.
    bool continuitySolved = false;
    if (options_.solveContinuity) {
      timer.reset();
      continuitySolved = continuity_->assemble_and_solve();
      Kokkos::fence();
      continuity_->add_time_solve_and_update(timer.seconds());
    }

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
LowMachEquationSystem::compute_courant_reynolds()
{
  courantReynolds_->execute();

  MareXEnv::self().marexOutputP0()
    << name() << std::scientific << std::setprecision(6)
    << ": Courant min/max " << courantReynolds_->min_courant() << " / "
    << courantReynolds_->max_courant() << ", Reynolds min/max "
    << courantReynolds_->min_reynolds() << " / "
    << courantReynolds_->max_reynolds() << std::endl;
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
LowMachEquationSystem::compute_adaptive_time_step()
{
  const TimeStepControlOptions& control = realm_.options().timeStepControl;
  const double dt = realm_.time_state().timeStep;

  courantReynolds_->execute();
  const double maxCourant = courantReynolds_->max_courant();

  // No flow: keep the time step.
  const double scaling = maxCourant > 0.0
    ? std::clamp(control.targetCourant / maxCourant,
                 1.0 / control.changeFactor, control.changeFactor)
    : 1.0;
  return dt * scaling;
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
