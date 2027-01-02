/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "equation_system/ContinuityEquationSystem.h"

#include "algorithm/AlgorithmType.h"
#include "algorithm/SolverAlgDriver.h"
#include "boundary_data/ConstantBoundaryData.h"
#include "continuity/AssembleContinuityFemElemAlg.h"
#include "continuity/AssembleContinuityFemInflowAlg.h"
#include "continuity/AssembleContinuityScsElemAlg.h"
#include "continuity/AssembleContinuityScsInflowAlg.h"
#include "equation_system/ProjectedNodalGradientEquationSystem.h"
#include "gradient/ComputeNodalGradPressureScsOpenAlg.h"
#include "gradient/ComputeNodalGradScalarDriver.h"
#include "gradient/ComputeNodalGradScalarScsBoundaryAlg.h"
#include "gradient/ComputeNodalGradScalarScsElemAlg.h"
#include "penalty/AssembleContinuityFemOpenAlg.h"
#include "penalty/AssembleContinuityScsOpenAlg.h"
#include "simulation/Realm.h"

#include <Kokkos_Core.hpp>

#include <stk_io/IossBridge.hpp>

#include <memory>
#include <ostream>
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
    throw std::runtime_error(std::string("Continuity: no field ") + name);
  }
  return *field;
}

} // namespace

ContinuityEquationSystem::ContinuityEquationSystem(
  Realm& realm,
  const EquationSystemOptions& options)
  : EquationSystem(realm, options)
{
  const auto& contributions = realm_.options().pdeContributions;
  const auto it = contributions.find("pressure");
  if (it == contributions.end()) {
    throw std::runtime_error(
      "Continuity " + name() + ": pde_contributions needs pressure");
  }
  terms_ = it->second;

  for (const std::string& term : terms_) {
    if (term != "advection") {
      throw std::runtime_error(
        "Continuity " + name() + ": unknown pressure term " + term);
    }
  }

  if (!realm_.linear_solver("pressure").useMueLu) {
    throw std::runtime_error(
      "Continuity " + name() + ": the pressure linear solver must use muelu");
  }

  if (realm_.options().consistentMassPressureGradient) {
    EquationSystemOptions pngOptions = options;
    pngOptions.name = "PNGradPEQS";
    pngEqs_ = std::make_unique<ProjectedNodalGradientEquationSystem>(
      realm, pngOptions, "pressure", "dpdx");
    pngEqs_->set_data_map(WALL, "pressure");
    pngEqs_->set_data_map(INFLOW, "pressure");
    pngEqs_->set_data_map(SYMMETRY, "pressure");
    pngEqs_->set_data_map(OPEN, "pressure_bc");
  }
}

ContinuityEquationSystem::~ContinuityEquationSystem() = default;

void
ContinuityEquationSystem::register_nodal_fields(const stk::mesh::PartVector& parts)
{
  stk::mesh::MetaData& meta = realm_.meta();
  const unsigned nDim = meta.spatial_dimension();

  pressure_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "pressure");
  pTmp_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "pTmp");
  dpdx_ = &meta.declare_field<double>(stk::topology::NODE_RANK, "dpdx");
  dpdxLagged_ =
    &meta.declare_field<double>(stk::topology::NODE_RANK, "dpdx_lagged");
  const auto vectorType = nDim == 3 ? stk::io::FieldOutputType::VECTOR_3D
                                    : stk::io::FieldOutputType::VECTOR_2D;
  stk::io::set_field_output_type(*dpdx_, vectorType);
  stk::io::set_field_output_type(*dpdxLagged_, vectorType);

  for (stk::mesh::Part* part : parts) {
    stk::mesh::put_field_on_mesh(*pressure_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*pTmp_, *part, nullptr);
    stk::mesh::put_field_on_mesh(*dpdx_, *part, nDim, nullptr);
    stk::mesh::put_field_on_mesh(*dpdxLagged_, *part, nDim, nullptr);
  }

  register_solution("pressure", *pressure_, *pTmp_, parts);

  if (pngEqs_) {
    pngEqs_->register_nodal_fields(parts);
  }
}

void
ContinuityEquationSystem::initialize_linear_system()
{
  EquationSystem::initialize_linear_system();
  if (pngEqs_) {
    pngEqs_->initialize_linear_system();
  }
}

void
ContinuityEquationSystem::initialize_connectivity()
{
  EquationSystem::initialize_connectivity();
  if (pngEqs_) {
    pngEqs_->initialize_connectivity();
  }
}

void
ContinuityEquationSystem::pre_timestep_work(const double time)
{
  EquationSystem::pre_timestep_work(time);
  if (pngEqs_) {
    pngEqs_->pre_timestep_work(time);
  }
}

void
ContinuityEquationSystem::register_wall_bc_fields(
  stk::mesh::Part& /*part*/,
  const WallBoundaryConditionOptions& /*bc*/)
{
  // No fields of its own: momentum declares velocity_bc_blowing.
}

void
ContinuityEquationSystem::register_open_bc_fields(
  stk::mesh::Part& part,
  const OpenBoundaryConditionOptions& bc)
{
  // The consistent gradient takes pressure_bc as a static pressure.
  if (pngEqs_ && bc.useTotalPressure) {
    throw std::runtime_error(
      "Continuity " + name() + ": open boundary " + bc.name +
      " cannot use a total pressure with consistent_mass_matrix_png");
  }

  // Weak implementation (penalty-based); nodal specified pressure.
  pressureBc_ = &realm_.meta().declare_field<double>(stk::topology::NODE_RANK,
                                                     "pressure_bc");
  stk::mesh::put_field_on_mesh(*pressureBc_, part, nullptr);

  // 1 where pressure_bc is a total pressure for entering flow, 0 otherwise.
  totalPressureFactor_ = &realm_.meta().declare_field<double>(
    stk::topology::NODE_RANK, "open_total_pressure_factor");
  stk::mesh::put_field_on_mesh(*totalPressureFactor_, part, nullptr);
}

void
ContinuityEquationSystem::register_interior_algorithm(stk::mesh::Part* part)
{
  for (const std::string& term : terms_) {
    if (term == "advection") {
      if (realm_.options().useFem) {
        driver_->add_algorithm<AssembleContinuityFemElemAlg>(
          INTERIOR, part, realm_.coordinates(), realm_field(realm_, "density"),
          realm_field(realm_, "velocity"), *pressure_, *dpdx_,
          realm_.time_state());
      }
      else {
        driver_->add_algorithm<AssembleContinuityScsElemAlg>(
          INTERIOR, part, realm_.coordinates(), realm_field(realm_, "density"),
          realm_field(realm_, "velocity"), *pressure_, *dpdx_,
          realm_.time_state());
      }
    }
  }

  if (realm_.options().useFem && !pngEqs_ && part->topology() == stk::topology::TET_10) {
    throw std::runtime_error(
      "Continuity " + name()
      + ": a Galerkin Tet10 block needs consistent_mass_matrix_png for pressure");
  }

  // Projected nodal gradient; interior SCS contribution. Lumped, the Tet4
  // control-volume and Galerkin gradients are the same.
  if (pngEqs_) {
    pngEqs_->register_interior_algorithm(part);
  }
  else {
    if (!gradDriver_) {
      gradDriver_ =
        std::make_unique<ComputeNodalGradScalarDriver>(realm_.bulk(), *dpdx_);
    }
    gradDriver_->add_algorithm<ComputeNodalGradScalarScsElemAlg>(
      INTERIOR, part, realm_.coordinates(), realm_.dual_nodal_volume(),
      *pressure_, *dpdx_);
  }
}

void
ContinuityEquationSystem::register_wall_bc(
  stk::mesh::Part* part,
  const WallBoundaryConditionOptions& bc)
{
  // Mass flow through the wall (blowing), set by momentum's boundary data.
  if (realm_.options().useFem) {
    driver_->add_algorithm<AssembleContinuityFemInflowAlg>(
      WALL, part, realm_.coordinates(), realm_field(realm_, "density"),
      realm_field(realm_, "velocity_bc_blowing"), realm_.time_state());
  }
  else {
    driver_->add_algorithm<AssembleContinuityScsInflowAlg>(
      WALL, part, realm_.coordinates(), realm_field(realm_, "density"),
      realm_field(realm_, "velocity_bc_blowing"), realm_.time_state());
  }

  // Gradient closure with the pressure itself.
  if (pngEqs_) {
    pngEqs_->register_wall_bc(part, bc);
  }
  else {
    gradDriver_->add_algorithm<ComputeNodalGradScalarScsBoundaryAlg>(
      WALL, part, realm_.coordinates(), realm_.dual_nodal_volume(),
      *pressure_, *dpdx_);
  }
}

void
ContinuityEquationSystem::register_open_bc(
  stk::mesh::Part* part,
  const OpenBoundaryConditionOptions& bc)
{
  // Specified pressure, set by populate_boundary_data.
  add_boundary_data(
    std::make_unique<ConstantBoundaryData>(*pressureBc_, *part, bc.pressure));
  add_boundary_data(std::make_unique<ConstantBoundaryData>(
    *totalPressureFactor_, *part, bc.useTotalPressure ? 1.0 : 0.0));

  stk::mesh::Field<double>& density = realm_field(realm_, "density");
  stk::mesh::Field<double>& velocity = realm_field(realm_, "velocity");

  // Weak implementation (penalty-based) of the open pressure.
  if (realm_.options().useFem) {
    driver_->add_algorithm<AssembleContinuityFemOpenAlg>(
      OPEN, part, realm_.coordinates(), density, velocity, *pressure_,
      *pressureBc_, *totalPressureFactor_, *dpdx_, realm_.time_state(),
      realm_.options().openPenaltyFactor);
  }
  else {
    driver_->add_algorithm<AssembleContinuityScsOpenAlg>(
      OPEN, part, realm_.coordinates(), density, velocity, *pressure_,
      *pressureBc_, *totalPressureFactor_, *dpdx_, realm_.time_state(),
      realm_.options().openPenaltyFactor);
  }

  // Gradient closure with the open pressure.
  if (pngEqs_) {
    pngEqs_->register_open_bc(part, bc);
  }
  else {
    gradDriver_->add_algorithm<ComputeNodalGradPressureScsOpenAlg>(
      OPEN, part, realm_.coordinates(), realm_.dual_nodal_volume(), density,
      velocity, *pressureBc_, *totalPressureFactor_, *dpdx_);
  }
}

void
ContinuityEquationSystem::register_inflow_bc(
  stk::mesh::Part* part,
  const InflowBoundaryConditionOptions& bc)
{
  // Mass flow of the specified velocity, set by momentum's boundary data.
  if (realm_.options().useFem) {
    driver_->add_algorithm<AssembleContinuityFemInflowAlg>(
      INFLOW, part, realm_.coordinates(), realm_field(realm_, "density"),
      realm_field(realm_, "velocity_bc_mass"), realm_.time_state());
  }
  else {
    driver_->add_algorithm<AssembleContinuityScsInflowAlg>(
      INFLOW, part, realm_.coordinates(), realm_field(realm_, "density"),
      realm_field(realm_, "velocity_bc_mass"), realm_.time_state());
  }

  // Gradient closure with the pressure itself.
  if (pngEqs_) {
    pngEqs_->register_inflow_bc(part, bc);
  }
  else {
    gradDriver_->add_algorithm<ComputeNodalGradScalarScsBoundaryAlg>(
      INFLOW, part, realm_.coordinates(), realm_.dual_nodal_volume(),
      *pressure_, *dpdx_);
  }
}

void
ContinuityEquationSystem::register_symmetry_bc(
  stk::mesh::Part* part,
  const SymmetryBoundaryConditionOptions& bc)
{
  // No mass flow; gradient closure with the pressure itself.
  if (pngEqs_) {
    pngEqs_->register_symmetry_bc(part, bc);
  }
  else {
    gradDriver_->add_algorithm<ComputeNodalGradScalarScsBoundaryAlg>(
      SYMMETRY, part, realm_.coordinates(), realm_.dual_nodal_volume(),
      *pressure_, *dpdx_);
  }
}

void
ContinuityEquationSystem::compute_projected_nodal_gradient()
{
  Kokkos::Timer timer;
  if (pngEqs_) {
    // Linear in dpdx, so one solve.
    pngEqs_->assemble_and_solve();
    Kokkos::fence();
    pngEqs_->add_time_solve_and_update(timer.seconds());
  }
  else {
    gradDriver_->execute();
    Kokkos::fence();
    timeMisc_ += timer.seconds();
  }
}

void
ContinuityEquationSystem::dump_timers(std::ostream& log) const
{
  EquationSystem::dump_timers(log);
  if (pngEqs_) {
    pngEqs_->dump_timers(log);
  }
}

} // namespace mare
