/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef PROJECTED_NODAL_GRADIENT_EQUATION_SYSTEM_H
#define PROJECTED_NODAL_GRADIENT_EQUATION_SYSTEM_H

#include "algorithm/AlgorithmType.h"
#include "equation_system/EquationSystem.h"

#include <stk_mesh/base/Field.hpp>

#include <map>
#include <string>

// Projected nodal gradient G_j q of a scalar with the consistent mass matrix,
//   Int_S q n_j dS - Int_V G_j q dV = 0,
// solved as a 3x3 block system for the gradient's increment. The system that
// owns it declares the scalar and the gradient, and names the field used at
// walls, inflows and symmetry planes with set_data_map; open boundaries use the
// open pressure.

namespace mare{

class ProjectedNodalGradientEquationSystem : public EquationSystem
{
public:

  ProjectedNodalGradientEquationSystem(
    Realm& realm,
    const EquationSystemOptions& options,
    const std::string& scalarName,
    const std::string& gradientName);

  // The nodal field that supplies q at a type of boundary.
  void set_data_map(AlgorithmType bcType, const std::string& fieldName);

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

  void register_inflow_bc(
    stk::mesh::Part* part,
    const InflowBoundaryConditionOptions& bc) override;

  void register_symmetry_bc(
    stk::mesh::Part* part,
    const SymmetryBoundaryConditionOptions& bc) override;

private:

  // A nodal field declared by another system.
  stk::mesh::Field<double>& nodal_field(const std::string& name) const;

  // The field set for this type of boundary; throws if there is none.
  const std::string& get_name_given_bc(AlgorithmType bcType) const;

  // Int_S q n_j dS with the field set for this type of boundary.
  void add_boundary_algorithm(AlgorithmType bcType, stk::mesh::Part* part);

  const std::string scalarName_;
  const std::string gradientName_;
  std::map<AlgorithmType, std::string> dataMap_;
};

} // namespace mare

#endif
