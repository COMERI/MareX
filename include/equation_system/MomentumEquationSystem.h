/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MOMENTUM_EQUATION_SYSTEM_H
#define MOMENTUM_EQUATION_SYSTEM_H

#include "equation_system/EquationSystem.h"

#include <stk_mesh/base/Field.hpp>

#include <array>
#include <string>
#include <vector>

// Momentum, rho du/dt + div(mdot u + p I - tau) = f, solved monolithically
// (3x3 blocks) for the velocity increment. Interior terms come from
// pde_contributions for velocity (time or lumped_time, advection (with the
// pressure), diffusion, body_force, the force from source_term_parameters);
// walls are a weak velocity (penalty, velocity_bc) and, with advection, the
// wall pressure; open boundaries the viscous flux with its normal component
// removed and, with advection, the open advection and pressure
// (open_velocity_bc entering); inflows the same weak velocity and pressure
// with velocity_bc_mass, which with advection also carries the mass (at a wall
// velocity_bc_blowing does, zero). The other mass flows come from continuity's
// fields.

namespace mare{

class MomentumEquationSystem : public EquationSystem
{
public:

  MomentumEquationSystem(Realm& realm, const EquationSystemOptions& options);

  void register_nodal_fields(const stk::mesh::PartVector& parts) override;

  void register_wall_bc_fields(
    stk::mesh::Part& part,
    const WallBoundaryConditionOptions& bc) override;

  void register_open_bc_fields(
    stk::mesh::Part& part,
    const OpenBoundaryConditionOptions& bc) override;

  void register_inflow_bc_fields(
    stk::mesh::Part& part,
    const InflowBoundaryConditionOptions& bc) override;

  void register_interior_algorithm(stk::mesh::Part* part) override;

  void register_wall_bc(
    stk::mesh::Part* part,
    const WallBoundaryConditionOptions& bc) override;

  void register_open_bc(
    stk::mesh::Part* part,
    const OpenBoundaryConditionOptions& bc) override;

  void register_inflow_bc(
    stk::mesh::Part* part,
    const InflowBoundaryConditionOptions& bc) override;

  stk::mesh::Field<double>& velocity() { return *velocity_; }

  stk::mesh::Field<double>& velocity_lagged() { return *velocityLagged_; }

  stk::mesh::Field<double>& density() { return *density_; }

  stk::mesh::Field<double>& viscosity() { return *viscosity_; }

  // u -= tau/rho (dpdx - dpdxLagged) on every node with velocity.
  void project_nodal_velocity(
    const stk::mesh::Field<double>& dpdx,
    const stk::mesh::Field<double>& dpdxLagged,
    const double tau);

private:

  // Without advection, a zero pressure for walls and inflows.
  void register_pressure_bc_zero(stk::mesh::Part& part);

  // The pressure of walls and inflows: the solution's with advection, else
  // zero.
  stk::mesh::Field<double>& boundary_pressure(stk::mesh::Part& part);

  // Interior terms of the momentum equation.
  std::vector<std::string> terms_;

  std::array<double, 3> bodyForce_ = {0.0, 0.0, 0.0};

  stk::mesh::Field<double>* velocity_ = nullptr;
  stk::mesh::Field<double>* uTmp_ = nullptr;
  stk::mesh::Field<double>* viscosity_ = nullptr;
  stk::mesh::Field<double>* density_ = nullptr;
  stk::mesh::Field<double>* velocityLagged_ = nullptr;
  stk::mesh::Field<double>* velocityBc_ = nullptr;
  stk::mesh::Field<double>* velocityBcBlowing_ = nullptr;
  stk::mesh::Field<double>* openVelocityBc_ = nullptr;
  stk::mesh::Field<double>* velocityBcMass_ = nullptr;
  stk::mesh::Field<double>* velocityBcZero_ = nullptr;
  stk::mesh::Field<double>* pressureBcZero_ = nullptr;

  bool advection_ = false;
};

} // namespace mare

#endif
