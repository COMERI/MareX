/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/MomentumEquationSystem.h"

#include "advection/AssembleMomentumAdvectionScsElemAlg.h"
#include "advection/AssembleMomentumAdvectionScsOpenAlg.h"
#include "advection/AssembleMomentumPressureScsWallAlg.h"
#include "algorithm/AlgorithmType.h"
#include "algorithm/SolverAlgDriver.h"
#include "boundary_data/ConstantBoundaryData.h"
#include "diffusion/AssembleMomentumDiffusionScsElemAlg.h"
#include "diffusion/AssembleMomentumDiffusionScsOpenAlg.h"
#include "diffusion/AssembleMomentumDiffusionScsPenaltyWallAlg.h"
#include "fused/AssembleMomentumTimeAdvDiffElemAlg.h"
#include "simulation/Realm.h"
#include "source/AssembleMomentumBodyForceScvElemAlg.h"
#include "time/AssembleMomentumTimeScvElemAlg.h"

#include <Kokkos_Core.hpp>

#include <stk_io/IossBridge.hpp>
#include <stk_mesh/base/GetNgpMesh.hpp>
#include <stk_mesh/base/NgpForEachEntity.hpp>
#include <stk_mesh/base/NgpMesh.hpp>
#include <stk_mesh/base/NgpTypes.hpp>

#include <memory>
#include <stdexcept>
#include <string>

namespace mare{
namespace{

// Penalty factor of the weak wall velocity.
constexpr double penaltyFactor = 2.0;

// Penalty factor of the open pressure (continuity's).
constexpr double openPenaltyFactor = 2.0;

// A field another system of the realm declared.
stk::mesh::Field<double>& realm_field(Realm& realm, const char* name)
{
  auto* field =
    realm.meta().get_field<double>(stk::topology::NODE_RANK, name);
  if (field == nullptr) {
    throw std::runtime_error(std::string("Momentum: no field ") + name);
  }
  return *field;
}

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

  // A fused term counts as each of its terms.
  int numTimeTerms = 0;
  int numAdvectionTerms = 0;
  int numDiffusionTerms = 0;
  for (const std::string& term : terms_) {
    if (term == "time" || term == "lumped_time") {
      ++numTimeTerms;
    }
    else if (term == "advection") {
      ++numAdvectionTerms;
    }
    else if (term == "diffusion") {
      ++numDiffusionTerms;
    }
    else if (term == "time_advection_diffusion"
             || term == "lumped_time_advection_diffusion") {
      ++numTimeTerms;
      ++numAdvectionTerms;
      ++numDiffusionTerms;
    }
  }
  if (numTimeTerms > 1 || numAdvectionTerms > 1 || numDiffusionTerms > 1) {
    throw std::runtime_error(
      "Momentum " + name()
      + ": each of time, advection and diffusion at most once (fused terms count as each)");
  }
  advection_ = numAdvectionTerms == 1;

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
    else if (term != "diffusion" && term != "time" && term != "lumped_time"
             && term != "advection" && term != "time_advection_diffusion"
             && term != "lumped_time_advection_diffusion") {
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
  density_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "density");
  velocityLagged_ =
    &meta.declare_field<double>(stk::topology::NODE_RANK, "velocity_lagged");
  stk::io::set_field_output_type(*velocity_, vectorType);
  stk::io::set_field_output_type(*uTmp_, vectorType);
  stk::io::set_field_output_type(*velocityLagged_, vectorType);

  for (stk::mesh::Part* part : parts) {
    stk::mesh::put_field_on_mesh(*velocity_, *part, nDim, nullptr);
    stk::mesh::put_field_on_mesh(*uTmp_, *part, nDim, nullptr);
    stk::mesh::put_field_on_mesh(*viscosity_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*density_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*velocityLagged_, *part, nDim, nullptr);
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
MomentumEquationSystem::register_open_bc_fields(
  stk::mesh::Part& part,
  const OpenBoundaryConditionOptions& /*bc*/)
{
  stk::mesh::MetaData& meta = realm_.meta();
  const unsigned nDim = meta.spatial_dimension();

  // Specified velocity of entering flow (its tangential part is used).
  openVelocityBc_ =
    &meta.declare_field<double>(stk::topology::NODE_RANK, "open_velocity_bc");
  stk::io::set_field_output_type(*openVelocityBc_, nDim == 3
                                                     ? stk::io::FieldOutputType::VECTOR_3D
                                                     : stk::io::FieldOutputType::VECTOR_2D);
  stk::mesh::put_field_on_mesh(*openVelocityBc_, part, nDim, nullptr);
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
    else if (term == "time" || term == "lumped_time") {
      driver_->add_algorithm<AssembleMomentumTimeScvElemAlg>(
        INTERIOR, part, realm_.coordinates(), *density_, *velocity_,
        realm_.time_state(), term == "lumped_time");
    }
    else if (term == "time_advection_diffusion"
             || term == "lumped_time_advection_diffusion") {
      driver_->add_algorithm<AssembleMomentumTimeAdvDiffElemAlg>(
        INTERIOR, part, realm_.coordinates(), *density_, *viscosity_,
        *velocity_, *velocityLagged_, realm_field(realm_, "pressure"),
        realm_field(realm_, "dpdx_lagged"), realm_.time_state(),
        realm_.options().divUStressScaling,
        term == "lumped_time_advection_diffusion");
    }
    else if (term == "advection") {
      driver_->add_algorithm<AssembleMomentumAdvectionScsElemAlg>(
        INTERIOR, part, realm_.coordinates(), *density_, *velocity_,
        *velocityLagged_, realm_field(realm_, "pressure"),
        realm_field(realm_, "dpdx_lagged"), realm_.time_state());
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

  // Wall pressure, closing the pressure flux of advection.
  if (advection_) {
    driver_->add_algorithm<AssembleMomentumPressureScsWallAlg>(
      WALL, part, realm_.coordinates(), realm_field(realm_, "pressure"));
  }
}

void
MomentumEquationSystem::register_open_bc(
  stk::mesh::Part* part,
  const OpenBoundaryConditionOptions& bc)
{
  // Specified velocity of entering flow, zero when not given, set by
  // populate_boundary_data.
  const std::vector<double> velocity =
    bc.velocity.empty() ? std::vector<double>(realm_.meta().spatial_dimension(), 0.0)
                        : bc.velocity;
  add_boundary_data(
    std::make_unique<ConstantBoundaryData>(*openVelocityBc_, *part, velocity));

  // Viscous flux with the normal component removed.
  driver_->add_algorithm<AssembleMomentumDiffusionScsOpenAlg>(
    OPEN, part, realm_.coordinates(), *velocity_, *viscosity_);

  // Advection and the open pressure.
  if (advection_) {
    driver_->add_algorithm<AssembleMomentumAdvectionScsOpenAlg>(
      OPEN, part, realm_.coordinates(), *density_, *velocity_,
      *velocityLagged_, *openVelocityBc_, realm_field(realm_, "pressure"),
      realm_field(realm_, "pressure_bc"),
      realm_field(realm_, "open_total_pressure_factor"),
      realm_field(realm_, "dpdx_lagged"),
      realm_.time_state(), openPenaltyFactor);
  }
}

void
MomentumEquationSystem::project_nodal_velocity(
  const stk::mesh::Field<double>& dpdx,
  const stk::mesh::Field<double>& dpdxLagged,
  const double tau)
{
  stk::mesh::NgpMesh& ngpMesh = stk::mesh::get_updated_ngp_mesh(realm_.bulk());

  auto velocityData =
    velocity_->data<
      stk::mesh::ReadWrite,
      stk::ngp::DeviceSpace>();

  auto densityData =
    density_->data<
      stk::mesh::ReadOnly,
      stk::ngp::DeviceSpace>();

  auto dpdxData =
    dpdx.data<
      stk::mesh::ReadOnly,
      stk::ngp::DeviceSpace>();

  auto dpdxLaggedData =
    dpdxLagged.data<
      stk::mesh::ReadOnly,
      stk::ngp::DeviceSpace>();

  const int nDim = static_cast<int>(realm_.meta().spatial_dimension());

  stk::mesh::for_each_entity_run(
    ngpMesh,
    stk::topology::NODE_RANK,
    stk::mesh::selectField(*velocity_) & stk::mesh::selectField(dpdx),
    KOKKOS_LAMBDA(const stk::mesh::FastMeshIndex& index) {
      const double fac =
        tau / densityData.entity_values(index)(stk::mesh::ComponentIdx(0));
      auto u = velocityData.entity_values(index);
      auto gp = dpdxData.entity_values(index);
      auto gpLagged = dpdxLaggedData.entity_values(index);
      for (int j = 0; j < nDim; ++j) {
        const stk::mesh::ComponentIdx c(j);
        u(c) -= fac * (gp(c) - gpLagged(c));
      }
    });
}

} // namespace mare
