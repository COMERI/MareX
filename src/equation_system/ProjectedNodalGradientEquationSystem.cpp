/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/ProjectedNodalGradientEquationSystem.h"

#include "algorithm/SolverAlgDriver.h"
#include "gradient/AssembleProjectedNodalGradElemSolverAlg.h"
#include "gradient/AssembleProjectedNodalGradFemElemAlg.h"
#include "pressure/AssemblePressureFemBoundaryAlg.h"
#include "pressure/AssemblePressureFemOpenAlg.h"
#include "pressure/AssemblePressureScsBoundaryAlg.h"
#include "pressure/AssemblePressureScsOpenAlg.h"
#include "simulation/Realm.h"

#include <stdexcept>

namespace mare{

ProjectedNodalGradientEquationSystem::ProjectedNodalGradientEquationSystem(
  Realm& realm,
  const EquationSystemOptions& options,
  const std::string& scalarName,
  const std::string& gradientName)
  : EquationSystem(realm, options),
    scalarName_(scalarName),
    gradientName_(gradientName)
{
  // nothing to do
}

void
ProjectedNodalGradientEquationSystem::set_data_map(
  const AlgorithmType bcType,
  const std::string& fieldName)
{
  dataMap_[bcType] = fieldName;
}

const std::string&
ProjectedNodalGradientEquationSystem::get_name_given_bc(
  const AlgorithmType bcType) const
{
  const auto it = dataMap_.find(bcType);
  if (it == dataMap_.end()) {
    throw std::runtime_error(
      name() + ": no field set for boundary type " + std::to_string(bcType));
  }
  return it->second;
}

stk::mesh::Field<double>&
ProjectedNodalGradientEquationSystem::nodal_field(
  const std::string& name) const
{
  auto* field =
    realm_.meta().get_field<double>(stk::topology::NODE_RANK, name);
  if (field == nullptr) {
    throw std::runtime_error(
      "Projected nodal gradient: no field " + name);
  }
  return *field;
}

void
ProjectedNodalGradientEquationSystem::register_nodal_fields(
  const stk::mesh::PartVector& parts)
{
  stk::mesh::MetaData& meta = realm_.meta();
  const unsigned nDim = meta.spatial_dimension();

  auto& increment = meta.declare_field<double>(
    stk::topology::NODE_RANK, gradientName_ + "Tmp");
  for (stk::mesh::Part* part : parts) {
    stk::mesh::put_field_on_mesh(increment, *part, nDim, nullptr);
  }

  register_solution(
    gradientName_, nodal_field(gradientName_), increment, parts, nDim);
}

void
ProjectedNodalGradientEquationSystem::register_wall_bc_fields(
  stk::mesh::Part& /*part*/,
  const WallBoundaryConditionOptions& /*bc*/)
{
  // nothing to do
}

void
ProjectedNodalGradientEquationSystem::register_interior_algorithm(
  stk::mesh::Part* part)
{
  if (realm_.options().useFem) {
    driver_->add_algorithm<AssembleProjectedNodalGradFemElemAlg>(
      INTERIOR, part, realm_.coordinates(), nodal_field(scalarName_), *solution_);
  }
  else {
    driver_->add_algorithm<AssembleProjectedNodalGradElemSolverAlg>(
      INTERIOR, part, realm_.coordinates(), nodal_field(scalarName_), *solution_);
  }
}

void
ProjectedNodalGradientEquationSystem::add_boundary_algorithm(
  const AlgorithmType bcType,
  stk::mesh::Part* part)
{
  if (realm_.options().useFem) {
    driver_->add_algorithm<AssemblePressureFemBoundaryAlg>(
      bcType, part, realm_.coordinates(),
      nodal_field(get_name_given_bc(bcType)));
  }
  else {
    driver_->add_algorithm<AssemblePressureScsBoundaryAlg>(
      bcType, part, realm_.coordinates(),
      nodal_field(get_name_given_bc(bcType)));
  }
}

void
ProjectedNodalGradientEquationSystem::register_wall_bc(
  stk::mesh::Part* part,
  const WallBoundaryConditionOptions& /*bc*/)
{
  add_boundary_algorithm(WALL, part);
}

void
ProjectedNodalGradientEquationSystem::register_open_bc(
  stk::mesh::Part* part,
  const OpenBoundaryConditionOptions& /*bc*/)
{
  // Static, or total where fluid is entrained.
  if (realm_.options().useFem) {
    driver_->add_algorithm<AssemblePressureFemOpenAlg>(
      OPEN, part, realm_.coordinates(), nodal_field("density"),
      nodal_field("velocity"), nodal_field("pressure_bc"),
      nodal_field("open_total_pressure_factor"));
  }
  else {
    driver_->add_algorithm<AssemblePressureScsOpenAlg>(
      OPEN, part, realm_.coordinates(), nodal_field("density"),
      nodal_field("velocity"), nodal_field("pressure_bc"),
      nodal_field("open_total_pressure_factor"));
  }
}

void
ProjectedNodalGradientEquationSystem::register_inflow_bc(
  stk::mesh::Part* part,
  const InflowBoundaryConditionOptions& /*bc*/)
{
  add_boundary_algorithm(INFLOW, part);
}

void
ProjectedNodalGradientEquationSystem::register_symmetry_bc(
  stk::mesh::Part* part,
  const SymmetryBoundaryConditionOptions& /*bc*/)
{
  add_boundary_algorithm(SYMMETRY, part);
}

} // namespace mare
