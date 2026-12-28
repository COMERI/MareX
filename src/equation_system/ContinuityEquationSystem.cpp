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
#include "continuity/AssembleContinuityScsElemAlg.h"
#include "continuity/AssembleContinuityScsInflowAlg.h"
#include "penalty/AssembleContinuityScsOpenAlg.h"
#include "gradient/ComputeNodalGradPressureScsOpenAlg.h"
#include "gradient/ComputeNodalGradScalarDriver.h"
#include "gradient/ComputeNodalGradScalarScsBoundaryAlg.h"
#include "gradient/ComputeNodalGradScalarScsElemAlg.h"
#include "simulation/Realm.h"

#include <Kokkos_Core.hpp>

#include <stk_io/IossBridge.hpp>

#include <memory>
#include <stdexcept>
#include <string>

namespace mare{
namespace{

// Penalty factor of the weak open pressure.
constexpr double penaltyFactor = 2.0;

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
  const OpenBoundaryConditionOptions& /*bc*/)
{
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
      driver_->add_algorithm<AssembleContinuityScsElemAlg>(
        INTERIOR, part, realm_.coordinates(), realm_field(realm_, "density"),
        realm_field(realm_, "velocity"), *pressure_, *dpdx_,
        realm_.time_state());
    }
  }

  // Projected nodal gradient; interior SCS contribution.
  if (!gradDriver_) {
    gradDriver_ =
      std::make_unique<ComputeNodalGradScalarDriver>(realm_.bulk(), *dpdx_);
  }
  gradDriver_->add_algorithm<ComputeNodalGradScalarScsElemAlg>(
    INTERIOR, part, realm_.coordinates(), realm_.dual_nodal_volume(),
    *pressure_, *dpdx_);
}

void
ContinuityEquationSystem::register_wall_bc(
  stk::mesh::Part* part,
  const WallBoundaryConditionOptions& /*bc*/)
{
  // Mass flow through the wall (blowing), set by momentum's boundary data.
  driver_->add_algorithm<AssembleContinuityScsInflowAlg>(
    WALL, part, realm_.coordinates(), realm_field(realm_, "density"),
    realm_field(realm_, "velocity_bc_blowing"), realm_.time_state());

  // Gradient closure with the pressure itself.
  gradDriver_->add_algorithm<ComputeNodalGradScalarScsBoundaryAlg>(
    WALL, part, realm_.coordinates(), realm_.dual_nodal_volume(),
    *pressure_, *dpdx_);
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
  driver_->add_algorithm<AssembleContinuityScsOpenAlg>(
    OPEN, part, realm_.coordinates(), density, velocity, *pressure_,
    *pressureBc_, *totalPressureFactor_, *dpdx_, realm_.time_state(),
    penaltyFactor);

  // Gradient closure with the open pressure.
  gradDriver_->add_algorithm<ComputeNodalGradPressureScsOpenAlg>(
    OPEN, part, realm_.coordinates(), realm_.dual_nodal_volume(), density,
    velocity, *pressureBc_, *totalPressureFactor_, *dpdx_);
}

void
ContinuityEquationSystem::register_inflow_bc(
  stk::mesh::Part* part,
  const InflowBoundaryConditionOptions& /*bc*/)
{
  // Mass flow of the specified velocity, set by momentum's boundary data.
  driver_->add_algorithm<AssembleContinuityScsInflowAlg>(
    INFLOW, part, realm_.coordinates(), realm_field(realm_, "density"),
    realm_field(realm_, "velocity_bc_mass"), realm_.time_state());

  // Gradient closure with the pressure itself.
  gradDriver_->add_algorithm<ComputeNodalGradScalarScsBoundaryAlg>(
    INFLOW, part, realm_.coordinates(), realm_.dual_nodal_volume(),
    *pressure_, *dpdx_);
}

void
ContinuityEquationSystem::register_symmetry_bc(
  stk::mesh::Part* part,
  const SymmetryBoundaryConditionOptions& /*bc*/)
{
  // No mass flow; gradient closure with the pressure itself.
  gradDriver_->add_algorithm<ComputeNodalGradScalarScsBoundaryAlg>(
    SYMMETRY, part, realm_.coordinates(), realm_.dual_nodal_volume(),
    *pressure_, *dpdx_);
}

void
ContinuityEquationSystem::compute_projected_nodal_gradient()
{
  Kokkos::Timer timer;
  gradDriver_->execute();
  Kokkos::fence();
  timeMisc_ += timer.seconds();
}

} // namespace mare
