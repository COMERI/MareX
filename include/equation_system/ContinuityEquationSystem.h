/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef CONTINUITY_EQUATION_SYSTEM_H
#define CONTINUITY_EQUATION_SYSTEM_H

#include "equation_system/EquationSystem.h"

#include <stk_mesh/base/Field.hpp>

#include <memory>
#include <string>
#include <vector>

// Continuity, div(rho u) = 0, solved for the pressure increment. Interior
// terms come from pde_contributions for pressure; open boundaries carry a
// specified pressure (pressure_bc), inflows the mass flow of a specified
// velocity (velocity_bc_mass), symmetry planes no mass flow. The projected
// nodal pressure gradient dpdx is computed on request by the low-Mach system.
// The linear solver is MueLu.

namespace mare{

class ComputeNodalGradScalarDriver;

class ContinuityEquationSystem : public EquationSystem
{
public:

  ContinuityEquationSystem(Realm& realm, const EquationSystemOptions& options);

  ~ContinuityEquationSystem() override;

  void register_nodal_fields(const stk::mesh::PartVector& parts) override;

  void register_wall_bc_fields(
    stk::mesh::Part& part,
    const WallBoundaryConditionOptions& bc) override;

  void register_open_bc_fields(
    stk::mesh::Part& part,
    const OpenBoundaryConditionOptions& bc) override;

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

  void register_symmetry_bc(
    stk::mesh::Part* part,
    const SymmetryBoundaryConditionOptions& bc) override;

  // dpdx from the SCS interior and boundary algorithms; timed as misc.
  void compute_projected_nodal_gradient();

  stk::mesh::Field<double>& pressure() { return *pressure_; }

  stk::mesh::Field<double>& dpdx() { return *dpdx_; }

  stk::mesh::Field<double>& dpdx_lagged() { return *dpdxLagged_; }

private:

  std::unique_ptr<ComputeNodalGradScalarDriver> gradDriver_;

  // Interior terms of the continuity equation.
  std::vector<std::string> terms_;

  stk::mesh::Field<double>* pressure_ = nullptr;
  stk::mesh::Field<double>* pTmp_ = nullptr;
  stk::mesh::Field<double>* pressureBc_ = nullptr;
  stk::mesh::Field<double>* totalPressureFactor_ = nullptr;
  stk::mesh::Field<double>* dpdx_ = nullptr;
  stk::mesh::Field<double>* dpdxLagged_ = nullptr;
};

} // namespace mare

#endif
