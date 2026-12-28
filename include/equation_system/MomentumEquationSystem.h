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

// Momentum, -div(tau) = f, solved monolithically (3x3 blocks) for the
// velocity increment. Interior terms come from pde_contributions for velocity
// (diffusion, body_force, the force from source_term_parameters); walls are a
// weak velocity (penalty, velocity_bc), open boundaries the viscous flux with
// its normal component removed. Advection and pressure come with continuity.

namespace mare{

class MomentumEquationSystem : public EquationSystem
{
public:

  MomentumEquationSystem(Realm& realm, const EquationSystemOptions& options);

  void register_nodal_fields(const stk::mesh::PartVector& parts) override;

  void register_wall_bc_fields(
    stk::mesh::Part& part,
    const WallBoundaryConditionOptions& bc) override;

  void register_interior_algorithm(stk::mesh::Part* part) override;

  void register_wall_bc(
    stk::mesh::Part* part,
    const WallBoundaryConditionOptions& bc) override;

  void register_open_bc(
    stk::mesh::Part* part,
    const OpenBoundaryConditionOptions& bc) override;

private:

  // Interior terms of the momentum equation.
  std::vector<std::string> terms_;

  std::array<double, 3> bodyForce_ = {0.0, 0.0, 0.0};

  stk::mesh::Field<double>* velocity_ = nullptr;
  stk::mesh::Field<double>* uTmp_ = nullptr;
  stk::mesh::Field<double>* viscosity_ = nullptr;
  stk::mesh::Field<double>* velocityBc_ = nullptr;
};

} // namespace mare

#endif
