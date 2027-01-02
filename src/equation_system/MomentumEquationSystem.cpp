/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/MomentumEquationSystem.h"

#include "advection/AssembleMomentumAdvectionFemOpenAlg.h"
#include "advection/AssembleMomentumAdvectionScsElemAlg.h"
#include "advection/AssembleMomentumAdvectionScsOpenAlg.h"
#include "advection/AssembleMomentumPstabFemElemAlg.h"
#include "algorithm/AlgorithmType.h"
#include "algorithm/SolverAlgDriver.h"
#include "boundary_data/ConstantBoundaryData.h"
#include "boundary_data/UserFunctionBoundaryData.h"
#include "diffusion/AssembleMomentumDiffusionFemOpenAlg.h"
#include "diffusion/AssembleMomentumDiffusionScsElemAlg.h"
#include "diffusion/AssembleMomentumDiffusionScsOpenAlg.h"
#include "diffusion/AssembleMomentumFemSymmetryAlg.h"
#include "diffusion/AssembleMomentumScsSymmetryAlg.h"
#include "env/MareXEnv.h"
#include "fused/AssembleMomentumTimeAdvDiffElemAlg.h"
#include "fused/AssembleMomentumTimeAdvDiffFemElemAlg.h"
#include "nso/AssembleMomentumNsoElemSolverAlg.h"
#include "nso/AssembleMomentumNsoFemElemAlg.h"
#include "penalty/AssembleMomentumPenaltyVelocityFemAlg.h"
#include "penalty/AssembleMomentumPenaltyVelocityScsAlg.h"
#include "pressure/AssembleMomentumPressureFemBoundaryAlg.h"
#include "pressure/AssembleMomentumPressureFemElemAlg.h"
#include "pressure/AssembleMomentumPressureFemOpenAlg.h"
#include "pressure/AssembleMomentumPressureScsBoundaryAlg.h"
#include "pressure/AssembleMomentumPressureScsElemAlg.h"
#include "pressure/AssembleMomentumPressureScsOpenAlg.h"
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
  int numPressureTerms = 0;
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
    else if (term == "pressure") {
      ++numPressureTerms;
    }
    else if (term == "time_advection_diffusion"
             || term == "lumped_time_advection_diffusion") {
      ++numTimeTerms;
      ++numAdvectionTerms;
      ++numDiffusionTerms;
    }
  }
  if (numTimeTerms > 1 || numAdvectionTerms > 1 || numDiffusionTerms > 1
      || numPressureTerms > 1) {
    throw std::runtime_error(
      "Momentum " + name()
      + ": each of time, advection, diffusion and pressure at most once"
        " (fused terms count as each)");
  }

  if (realm_.options().useFem) {
    for (const std::string& term : terms_) {
      if (term != "time_advection_diffusion"
          && term != "lumped_time_advection_diffusion"
          && term != "advection_pstab" && term != "nso_2nd_alt"
          && term != "pressure") {
        throw std::runtime_error(
          "Momentum " + name() + ": no Galerkin FEM algorithm for term " + term);
      }
    }
  }

  // No advection is Stokes flow: only mdot u_i is dropped, the pressure stays.
  advection_ = numAdvectionTerms == 1;
  pressure_ = numPressureTerms == 1;

  if (!pressure_) {
    MareXEnv::self().marexOutputP0()
      << "WARNING: Momentum " << name()
      << ": did you know that you are missing a pressure contribution? Add"
         " pressure to pde_contributions velocity" << std::endl;
  }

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
    else if (term != "diffusion" && term != "pressure" && term != "time"
             && term != "lumped_time"
             && term != "advection" && term != "time_advection_diffusion"
             && term != "lumped_time_advection_diffusion"
             && term != "nso_2nd_alt"
             && !(term == "advection_pstab" && realm_.options().useFem)) {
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

  // Velocity carrying mass through the wall (blowing), zero until there is an
  // input for it; its own field, so a node shared with an inflow keeps both
  // values.
  velocityBcBlowing_ = &meta.declare_field<double>(
    stk::topology::NODE_RANK, "velocity_bc_blowing");
  stk::io::set_field_output_type(*velocityBcBlowing_, nDim == 3
                                   ? stk::io::FieldOutputType::VECTOR_3D
                                   : stk::io::FieldOutputType::VECTOR_2D);
  stk::mesh::put_field_on_mesh(*velocityBcBlowing_, part, nDim, nullptr);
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
MomentumEquationSystem::register_inflow_bc_fields(
  stk::mesh::Part& part,
  const InflowBoundaryConditionOptions& /*bc*/)
{
  stk::mesh::MetaData& meta = realm_.meta();
  const unsigned nDim = meta.spatial_dimension();

  // Specified velocity of momentum and continuity; its own field, so a node
  // shared with a wall keeps both values.
  velocityBcMass_ = &meta.declare_field<double>(
    stk::topology::NODE_RANK, "velocity_bc_mass");
  stk::io::set_field_output_type(*velocityBcMass_, nDim == 3
                                   ? stk::io::FieldOutputType::VECTOR_3D
                                   : stk::io::FieldOutputType::VECTOR_2D);
  stk::mesh::put_field_on_mesh(*velocityBcMass_, part, nDim, nullptr);

  // Without advection (i.e., Stokes flow) the inflow carries no mdot u_i.
  if (!advection_) {
    velocityBcZero_ = &meta.declare_field<double>(
      stk::topology::NODE_RANK, "velocity_bc_zero");
    stk::mesh::put_field_on_mesh(*velocityBcZero_, part, nDim, nullptr);
  }
}

void
MomentumEquationSystem::register_interior_algorithm(stk::mesh::Part* part)
{
  // The advection terms take the pressure only for the stabilization in mdot;
  // p A_i is the pressure term's.
  for (const std::string& term : terms_) {
    if (term == "diffusion") {
      driver_->add_algorithm<AssembleMomentumDiffusionScsElemAlg>(
        INTERIOR, part, realm_.coordinates(), *velocity_, *viscosity_,
        realm_.options().divUStressScaling);
    }
    else if (term == "pressure") {
      if (realm_.options().useFem) {
        driver_->add_algorithm<AssembleMomentumPressureFemElemAlg>(
          INTERIOR, part, realm_.coordinates(), realm_field(realm_, "pressure"));
      }
      else {
        driver_->add_algorithm<AssembleMomentumPressureScsElemAlg>(
          INTERIOR, part, realm_.coordinates(), realm_field(realm_, "pressure"));
      }
    }
    else if (term == "nso_2nd_alt") {
      if (realm_.options().useFem) {
        driver_->add_algorithm<AssembleMomentumNsoFemElemAlg>(
          INTERIOR, part, realm_.coordinates(), *density_, *velocity_);
      }
      else {
        driver_->add_algorithm<AssembleMomentumNsoElemSolverAlg>(
          INTERIOR, part, realm_.coordinates(), *density_, *velocity_);
      }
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
      const bool lumpedMass = term == "lumped_time_advection_diffusion";
      if (realm_.options().useFem) {
        if (lumpedMass && part->topology() == stk::topology::TET_10) {
          throw std::runtime_error(
            "Momentum " + name() + ": no lumped mass for a Galerkin Tet10 block");
        }
        driver_->add_algorithm<AssembleMomentumTimeAdvDiffFemElemAlg>(
          INTERIOR, part, realm_.coordinates(), *density_, *viscosity_,
          *velocity_, *velocityLagged_, realm_field(realm_, "pressure"),
          realm_field(realm_, "dpdx_lagged"), realm_.time_state(),
          realm_.options().divUStressScaling, lumpedMass);
      }
      else {
        driver_->add_algorithm<AssembleMomentumTimeAdvDiffElemAlg>(
          INTERIOR, part, realm_.coordinates(), *density_, *viscosity_,
          *velocity_, *velocityLagged_, realm_field(realm_, "pressure"),
          realm_field(realm_, "dpdx_lagged"), realm_.time_state(),
          realm_.options().divUStressScaling, lumpedMass);
      }
    }
    else if (term == "advection_pstab") {
      driver_->add_algorithm<AssembleMomentumPstabFemElemAlg>(
        INTERIOR, part, realm_.coordinates(), *velocity_,
        realm_field(realm_, "pressure"), realm_field(realm_, "dpdx_lagged"),
        realm_.time_state());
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

  // No mass crosses the wall.
  add_boundary_data(std::make_unique<ConstantBoundaryData>(
    *velocityBcBlowing_, *part,
    std::vector<double>(realm_.meta().spatial_dimension(), 0.0)));

  // Viscous stress and penalty; mdot u_i only with blowing.
  if (realm_.options().useFem) {
    driver_->add_algorithm<AssembleMomentumPenaltyVelocityFemAlg>(
      WALL, part, realm_.coordinates(), *velocity_, *velocityBc_,
      *velocityBcBlowing_, *density_, *viscosity_,
      realm_.options().velocityPenaltyFactor,
      realm_.options().divUStressScaling);
  }
  else {
    driver_->add_algorithm<AssembleMomentumPenaltyVelocityScsAlg>(
      WALL, part, realm_.coordinates(), *velocity_, *velocityBc_,
      *velocityBcBlowing_, *density_, *viscosity_,
      realm_.options().velocityPenaltyFactor,
      realm_.options().divUStressScaling);
  }

  // Pressure p A_i, with the solution's pressure.
  if (pressure_) {
    if (realm_.options().useFem) {
      driver_->add_algorithm<AssembleMomentumPressureFemBoundaryAlg>(
        WALL, part, realm_.coordinates(), realm_field(realm_, "pressure"));
    }
    else {
      driver_->add_algorithm<AssembleMomentumPressureScsBoundaryAlg>(
        WALL, part, realm_.coordinates(), realm_field(realm_, "pressure"));
    }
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

  // Tangential viscous stress; the normal stress is the open pressure.
  if (realm_.options().useFem) {
    driver_->add_algorithm<AssembleMomentumDiffusionFemOpenAlg>(
      OPEN, part, realm_.coordinates(), *velocity_, *viscosity_);
  }
  else {
    driver_->add_algorithm<AssembleMomentumDiffusionScsOpenAlg>(
      OPEN, part, realm_.coordinates(), *velocity_, *viscosity_);
  }

  // Advection mdot u_i, leaving or entrained; none in Stokes flow.
  if (advection_) {
    if (realm_.options().useFem) {
      driver_->add_algorithm<AssembleMomentumAdvectionFemOpenAlg>(
        OPEN, part, realm_.coordinates(), *density_, *velocity_,
        *velocityLagged_, *openVelocityBc_, realm_field(realm_, "pressure"),
        realm_field(realm_, "pressure_bc"),
        realm_field(realm_, "open_total_pressure_factor"),
        realm_field(realm_, "dpdx_lagged"),
        realm_.time_state(), realm_.options().openPenaltyFactor);
    }
    else {
      driver_->add_algorithm<AssembleMomentumAdvectionScsOpenAlg>(
        OPEN, part, realm_.coordinates(), *density_, *velocity_,
        *velocityLagged_, *openVelocityBc_, realm_field(realm_, "pressure"),
        realm_field(realm_, "pressure_bc"),
        realm_field(realm_, "open_total_pressure_factor"),
        realm_field(realm_, "dpdx_lagged"),
        realm_.time_state(), realm_.options().openPenaltyFactor);
    }
  }

  // Pressure p A_i, with the specified open pressure.
  if (pressure_) {
    if (realm_.options().useFem) {
      driver_->add_algorithm<AssembleMomentumPressureFemOpenAlg>(
        OPEN, part, realm_.coordinates(), *density_, *velocityLagged_,
        realm_field(realm_, "pressure_bc"),
        realm_field(realm_, "open_total_pressure_factor"));
    }
    else {
      driver_->add_algorithm<AssembleMomentumPressureScsOpenAlg>(
        OPEN, part, realm_.coordinates(), *density_, *velocityLagged_,
        realm_field(realm_, "pressure_bc"),
        realm_field(realm_, "open_total_pressure_factor"));
    }
  }
}

void
MomentumEquationSystem::register_inflow_bc(
  stk::mesh::Part* part,
  const InflowBoundaryConditionOptions& bc)
{
  // Specified velocity, a value or a user function, set by
  // populate_boundary_data.
  const auto function = bc.userFunctions.find("velocity");
  if (function != bc.userFunctions.end()) {
    add_boundary_data(std::make_unique<UserFunctionBoundaryData>(
      realm_.bulk(), realm_.coordinates(), *velocityBcMass_, *part,
      function->first, function->second));
  }
  else {
    add_boundary_data(std::make_unique<ConstantBoundaryData>(
      *velocityBcMass_, *part, bc.velocity));
  }

  // Stokes flow: no mdot u_i.
  if (!advection_) {
    add_boundary_data(std::make_unique<ConstantBoundaryData>(
      *velocityBcZero_, *part,
      std::vector<double>(realm_.meta().spatial_dimension(), 0.0)));
  }

  // Weak implementation (penalty-based); with advection the specified velocity
  // also carries the mass, without it (i.e., Stokes flow) only the viscous
  // stress and penalty act.
  if (realm_.options().useFem) {
    driver_->add_algorithm<AssembleMomentumPenaltyVelocityFemAlg>(
      INFLOW, part, realm_.coordinates(), *velocity_, *velocityBcMass_,
      advection_ ? *velocityBcMass_ : *velocityBcZero_, *density_,
      *viscosity_,
      realm_.options().velocityPenaltyFactor, realm_.options().divUStressScaling);
  }
  else {
    driver_->add_algorithm<AssembleMomentumPenaltyVelocityScsAlg>(
      INFLOW, part, realm_.coordinates(), *velocity_, *velocityBcMass_,
      advection_ ? *velocityBcMass_ : *velocityBcZero_, *density_,
      *viscosity_,
      realm_.options().velocityPenaltyFactor, realm_.options().divUStressScaling);
  }

  // Pressure p A_i, with the solution's pressure.
  if (pressure_) {
    if (realm_.options().useFem) {
      driver_->add_algorithm<AssembleMomentumPressureFemBoundaryAlg>(
        INFLOW, part, realm_.coordinates(), realm_field(realm_, "pressure"));
    }
    else {
      driver_->add_algorithm<AssembleMomentumPressureScsBoundaryAlg>(
        INFLOW, part, realm_.coordinates(), realm_field(realm_, "pressure"));
    }
  }
}

void
MomentumEquationSystem::register_symmetry_bc(
  stk::mesh::Part* part,
  const SymmetryBoundaryConditionOptions& /*bc*/)
{
  // Normal viscous stress; no tangential stress (free slip), no mdot u_i and no
  // penalty.
  if (realm_.options().useFem) {
    driver_->add_algorithm<AssembleMomentumFemSymmetryAlg>(
      SYMMETRY, part, realm_.coordinates(), *velocity_, *viscosity_,
      realm_.options().divUStressScaling);
  }
  else {
    driver_->add_algorithm<AssembleMomentumScsSymmetryAlg>(
      SYMMETRY, part, realm_.coordinates(), *velocity_, *viscosity_,
      realm_.options().divUStressScaling);
  }

  // Pressure p A_i, with the solution's pressure.
  if (pressure_) {
    if (realm_.options().useFem) {
      driver_->add_algorithm<AssembleMomentumPressureFemBoundaryAlg>(
        SYMMETRY, part, realm_.coordinates(), realm_field(realm_, "pressure"));
    }
    else {
      driver_->add_algorithm<AssembleMomentumPressureScsBoundaryAlg>(
        SYMMETRY, part, realm_.coordinates(), realm_field(realm_, "pressure"));
    }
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
