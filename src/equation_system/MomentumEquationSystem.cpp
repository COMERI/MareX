/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/MomentumEquationSystem.h"

#include "algorithm/AlgorithmType.h"
#include "algorithm/SolverAlgDriver.h"
#include "boundary_data/ConstantBoundaryData.h"
#include "diffusion/AssembleMomentumDiffusionScsElemAlg.h"
#include "diffusion/AssembleMomentumDiffusionScsOpenAlg.h"
#include "diffusion/AssembleMomentumDiffusionScsPenaltyWallAlg.h"
#include "simulation/Realm.h"
#include "source/AssembleMomentumBodyForceScvElemAlg.h"

#include <stk_io/IossBridge.hpp>

#include <memory>
#include <stdexcept>

namespace mare{
namespace{

// Penalty factor of the weak wall velocity.
constexpr double penaltyFactor = 2.0;

} // namespace

MomentumEquationSystem::MomentumEquationSystem(
  Realm& realm,
  const EquationSystemOptions& options)
  : EquationSystem(realm, options)
{
  const auto& contributions = realm_.options().pdeContributions;
  const auto it = contributions.find("velocity");
  if (it == contributions.end()) {
    throw std::runtime_error(
      "Momentum " + name() + ": pde_contributions needs velocity");
  }
  terms_ = it->second;

  for (const std::string& term : terms_) {
    if (term == "body_force") {
      const auto& parameters = realm_.options().sourceTermParameters;
      const auto force = parameters.find("velocity");
      if (force == parameters.end() || force->second.size() != 3) {
        throw std::runtime_error(
          "Momentum " + name()
          + ": body_force needs source_term_parameters for velocity, three values");
      }
      bodyForce_ = {force->second[0], force->second[1], force->second[2]};
    }
    else if (term != "diffusion") {
      throw std::runtime_error(
        "Momentum " + name() + ": unknown velocity term " + term);
    }
  }
}

void
MomentumEquationSystem::register_nodal_fields(const stk::mesh::PartVector& parts)
{
  stk::mesh::MetaData& meta = realm_.meta();
  const unsigned nDim = meta.spatial_dimension();
  const auto vectorType = nDim == 3 ? stk::io::FieldOutputType::VECTOR_3D
                                    : stk::io::FieldOutputType::VECTOR_2D;

  velocity_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "velocity", 2);
  uTmp_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "uTmp");
  viscosity_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "viscosity");
  stk::io::set_field_output_type(*velocity_, vectorType);
  stk::io::set_field_output_type(*uTmp_, vectorType);

  for (stk::mesh::Part* part : parts) {
    stk::mesh::put_field_on_mesh(*velocity_, *part, nDim, nullptr);
    stk::mesh::put_field_on_mesh(*uTmp_, *part, nDim, nullptr);
    stk::mesh::put_field_on_mesh(*viscosity_, *part, nullptr);
  }

  register_solution("velocity", *velocity_, *uTmp_, parts, static_cast<int>(nDim));
}

void
MomentumEquationSystem::register_wall_bc_fields(
  stk::mesh::Part& part,
  const WallBoundaryConditionOptions& /*bc*/)
{
  stk::mesh::MetaData& meta = realm_.meta();
  const unsigned nDim = meta.spatial_dimension();

  // Weak implementation (penalty-based); nodal specified velocity.
  velocityBc_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "velocity_bc");
  stk::io::set_field_output_type(*velocityBc_, nDim == 3
                                                 ? stk::io::FieldOutputType::VECTOR_3D
                                                 : stk::io::FieldOutputType::VECTOR_2D);
  stk::mesh::put_field_on_mesh(*velocityBc_, part, nDim, nullptr);
}

void
MomentumEquationSystem::register_interior_algorithm(stk::mesh::Part* part)
{
  for (const std::string& term : terms_) {
    if (term == "diffusion") {
      driver_->add_algorithm<AssembleMomentumDiffusionScsElemAlg>(
        INTERIOR, part, realm_.coordinates(), *velocity_, *viscosity_,
        realm_.options().divUStressScaling);
    }
    else if (term == "body_force") {
      driver_->add_algorithm<AssembleMomentumBodyForceScvElemAlg>(
        INTERIOR, part, realm_.coordinates(), bodyForce_);
    }
  }
}

void
MomentumEquationSystem::register_wall_bc(
  stk::mesh::Part* part,
  const WallBoundaryConditionOptions& bc)
{
  // Weak implementation (penalty-based); specified velocity, no slip when not
  // given, set by populate_boundary_data.
  const std::vector<double> velocity =
    bc.velocity.empty() ? std::vector<double>(realm_.meta().spatial_dimension(), 0.0)
                        : bc.velocity;
  add_boundary_data(
    std::make_unique<ConstantBoundaryData>(*velocityBc_, *part, velocity));

  driver_->add_algorithm<AssembleMomentumDiffusionScsPenaltyWallAlg>(
    WALL, part, realm_.coordinates(), *velocity_, *velocityBc_, *viscosity_,
    penaltyFactor, realm_.options().divUStressScaling);
}

void
MomentumEquationSystem::register_open_bc(
  stk::mesh::Part* part,
  const OpenBoundaryConditionOptions& /*bc*/)
{
  // Viscous flux with the normal component removed; pressure and entrainment
  // come with advection.
  driver_->add_algorithm<AssembleMomentumDiffusionScsOpenAlg>(
    OPEN, part, realm_.coordinates(), *velocity_, *viscosity_);
}

} // namespace mare
