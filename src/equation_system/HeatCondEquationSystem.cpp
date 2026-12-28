/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/HeatCondEquationSystem.h"

#include "algorithm/AlgorithmType.h"
#include "algorithm/SolverAlgDriver.h"
#include "boundary_data/ConstantBoundaryData.h"
#include "boundary_data/UserFunctionBoundaryData.h"
#include "diffusion/AssembleConvectionScsWallAlg.h"
#include "diffusion/AssembleDiffusionScsElemAlg.h"
#include "diffusion/AssembleDiffusionScsPenaltyWallAlg.h"
#include "fused/AssembleHeatCondTimeDiffElemAlg.h"
#include "gradient/ComputeNodalGradScalarDriver.h"
#include "gradient/ComputeNodalGradScalarScsBoundaryAlg.h"
#include "gradient/ComputeNodalGradScalarScsElemAlg.h"
#include "simulation/Realm.h"
#include "source/AssembleSteadyThermal3dSrcScvElemAlg.h"
#include "time/AssembleHeatCondTimeScvElemAlg.h"

#include <Kokkos_Core.hpp>

#include <stk_io/IossBridge.hpp>

#include <memory>
#include <stdexcept>

namespace mare{
namespace{

// Penalty factor of the weak wall temperature.
constexpr double penaltyFactor = 2.0;

} // namespace

HeatCondEquationSystem::HeatCondEquationSystem(
  Realm& realm,
  const EquationSystemOptions& options)
  : EquationSystem(realm, options)
{
  const auto& contributions = realm_.options().pdeContributions;
  const auto it = contributions.find("temperature");
  if (it == contributions.end()) {
    throw std::runtime_error(
      "HeatConduction " + name() + ": pde_contributions needs temperature");
  }
  terms_ = it->second;

  // The fused lumped_time_diffusion counts as both a time and a diffusion term.
  int numTimeTerms = 0;
  int numDiffusionTerms = 0;
  for (const std::string& term : terms_) {
    if (term == "time" || term == "lumped_time") {
      ++numTimeTerms;
    }
    else if (term == "diffusion") {
      ++numDiffusionTerms;
    }
    else if (term == "lumped_time_diffusion") {
      ++numTimeTerms;
      ++numDiffusionTerms;
    }
    else if (term == "steady_3d_thermal") {
      // manufactured-solution source
    }
    else {
      throw std::runtime_error(
        "HeatConduction " + name() + ": unknown temperature term " + term);
    }
  }
  if (numTimeTerms > 1) {
    throw std::runtime_error(
      "HeatConduction " + name()
      + ": one of time, lumped_time and lumped_time_diffusion only");
  }
  if (numDiffusionTerms > 1) {
    throw std::runtime_error(
      "HeatConduction " + name()
      + ": one of diffusion and lumped_time_diffusion only");
  }
}

HeatCondEquationSystem::~HeatCondEquationSystem() = default;

void
HeatCondEquationSystem::register_nodal_fields(const stk::mesh::PartVector& parts)
{
  stk::mesh::MetaData& meta = realm_.meta();

  temperature_ =
    &meta.declare_field<double>(stk::topology::NODE_RANK, "temperature", 2);
  tTmp_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "tTmp");
  conductivity_ =
    &meta.declare_field<double>(stk::topology::NODE_RANK, "thermal_conductivity");
  density_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "density");
  specificHeat_ =
    &meta.declare_field<double>(stk::topology::NODE_RANK, "specific_heat");
  dtdx_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "dtdx");
  stk::io::set_field_output_type(*dtdx_, meta.spatial_dimension() == 3
                                           ? stk::io::FieldOutputType::VECTOR_3D
                                           : stk::io::FieldOutputType::VECTOR_2D);

  for (stk::mesh::Part* part : parts) {
    stk::mesh::put_field_on_mesh(*dtdx_, *part, meta.spatial_dimension(), nullptr);
    stk::mesh::put_field_on_mesh(*temperature_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*tTmp_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*conductivity_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*density_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*specificHeat_, *part, nullptr);
  }

  register_solution("temperature", *temperature_, *tTmp_, parts);
}

void
HeatCondEquationSystem::register_wall_bc_fields(
  stk::mesh::Part& part,
  const WallBoundaryConditionOptions& bc)
{
  stk::mesh::MetaData& meta = realm_.meta();

  if (bc.type == "temperature") {
    // Weak implementation (penalty-based); nodal specified temperature.
    temperatureBc_ =
      &meta.declare_field<double>(stk::topology::NODE_RANK, "temperature_bc");
    stk::mesh::put_field_on_mesh(*temperatureBc_, part, nullptr);
  }
  else if (bc.type == "convection") {
    // h*(T-Tref) contribution
    heatTransferCoeff_ =
      &meta.declare_field<double>(stk::topology::NODE_RANK,
                                  "heat_transfer_coefficient");
    referenceTemperature_ =
      &meta.declare_field<double>(stk::topology::NODE_RANK,
                                  "reference_temperature");
    stk::mesh::put_field_on_mesh(*heatTransferCoeff_, part, nullptr);
    stk::mesh::put_field_on_mesh(*referenceTemperature_, part, nullptr);
  }
}

void
HeatCondEquationSystem::register_interior_algorithm(stk::mesh::Part* part)
{
  for (const std::string& term : terms_) {
    if (term == "diffusion") {
      driver_->add_algorithm<AssembleDiffusionScsElemAlg>(
        INTERIOR, part, realm_.coordinates(), *temperature_, *conductivity_);
    }
    else if (term == "time" || term == "lumped_time") {
      driver_->add_algorithm<AssembleHeatCondTimeScvElemAlg>(
        INTERIOR, part, realm_.coordinates(), *density_, *specificHeat_,
        *temperature_, realm_.time_state(), term == "lumped_time");
    }
    else if (term == "lumped_time_diffusion") {
      driver_->add_algorithm<AssembleHeatCondTimeDiffElemAlg>(
        INTERIOR, part, realm_.coordinates(), *density_, *specificHeat_,
        *conductivity_, *temperature_, realm_.time_state(), true);
    }
    else if (term == "steady_3d_thermal") {
      driver_->add_algorithm<AssembleSteadyThermal3dSrcScvElemAlg>(
        INTERIOR, part, realm_.coordinates());
    }
  }

  // Projected nodal gradient; interior SCS contribution.
  if (!gradDriver_) {
    gradDriver_ =
      std::make_unique<ComputeNodalGradScalarDriver>(realm_.bulk(), *dtdx_);
  }
  gradDriver_->add_algorithm<ComputeNodalGradScalarScsElemAlg>(
    INTERIOR, part, realm_.coordinates(), realm_.dual_nodal_volume(),
    *temperature_, *dtdx_);
}

void
HeatCondEquationSystem::register_wall_bc(
  stk::mesh::Part* part,
  const WallBoundaryConditionOptions& bc)
{
  if (bc.type == "temperature") {
    // Weak implementation (penalty-based); specified temperature, a value or
    // a user function, set by populate_boundary_data.
    const auto function = bc.userFunctions.find("temperature");
    if (function != bc.userFunctions.end()) {
      add_boundary_data(std::make_unique<UserFunctionBoundaryData>(
        realm_.bulk(), realm_.coordinates(), *temperatureBc_, *part,
        function->first, function->second));
    }
    else {
      add_boundary_data(std::make_unique<ConstantBoundaryData>(
        *temperatureBc_, *part, bc.userData.at("temperature")));
    }

    driver_->add_algorithm<AssembleDiffusionScsPenaltyWallAlg>(
      WALL, part, realm_.coordinates(), *temperature_, *temperatureBc_,
      *conductivity_, penaltyFactor);

    // Gradient closure with the specified temperature.
    gradDriver_->add_algorithm<ComputeNodalGradScalarScsBoundaryAlg>(
      WALL, part, realm_.coordinates(), realm_.dual_nodal_volume(),
      *temperatureBc_, *dtdx_);
  }
  else {
    if (bc.type == "convection") {
      // h*(T-Tref) contribution; h and Tref set by populate_boundary_data.
      add_boundary_data(std::make_unique<ConstantBoundaryData>(
        *heatTransferCoeff_, *part, bc.userData.at("heat_transfer_coefficient")));
      add_boundary_data(std::make_unique<ConstantBoundaryData>(
        *referenceTemperature_, *part, bc.userData.at("reference_temperature")));

      driver_->add_algorithm<AssembleConvectionScsWallAlg>(
        WALL_HF, part, realm_.coordinates(), *temperature_, *heatTransferCoeff_,
        *referenceTemperature_);
    }
    // adiabatic: zero flux, nothing to assemble

    // Heat-flux walls: gradient closure with the temperature itself.
    gradDriver_->add_algorithm<ComputeNodalGradScalarScsBoundaryAlg>(
      WALL_HF, part, realm_.coordinates(), realm_.dual_nodal_volume(),
      *temperature_, *dtdx_);
  }
}

void
HeatCondEquationSystem::solve_and_update()
{
  // The gradient of the initial state, before the first iteration.
  if (isInit_) {
    compute_projected_nodal_gradient();
    isInit_ = false;
  }

  EquationSystem::solve_and_update();
}

void
HeatCondEquationSystem::post_update()
{
  compute_projected_nodal_gradient();
}

void
HeatCondEquationSystem::compute_projected_nodal_gradient()
{
  Kokkos::Timer timer;
  gradDriver_->execute();
  Kokkos::fence();
  timeMisc_ += timer.seconds();
}

} // namespace mare
