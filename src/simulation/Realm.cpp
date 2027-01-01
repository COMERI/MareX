/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "simulation/Realm.h"

#include "algorithm/AlgorithmType.h"
#include "env/MareXEnv.h"
#include "equation_system/HeatCondEquationSystem.h"
#include "equation_system/LowMachEquationSystem.h"
#include "gradient/ComputeNodalVolumeDriver.h"
#include "gradient/ComputeNodalVolumeScvElemAlg.h"
#include "initial_condition/ConstantInitialCondition.h"
#include "initial_condition/UserFunctionInitialCondition.h"
#include "post_processing/SolutionNormPostProcessing.h"
#include "property/ConstantMaterialProperty.h"
#include "simulation/Mesh.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/Comm.hpp>
#include <stk_mesh/base/FieldBLAS.hpp>

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace mare{

Realm::Realm(
  stk::ParallelMachine comm,
  const RealmOptions& options,
  const SimulationOptions& simulation,
  const TimeState& timeState)
  : comm_(comm),
    options_(options),
    simulation_(simulation),
    timeState_(timeState)
{
  for (const EquationSystemOptions& system : options_.systems) {
    if (system.type == "HeatConduction") {
      systems_.push_back(
        std::make_unique<HeatCondEquationSystem>(*this, system));
    }
    else if (system.type == "LowMachEOM") {
      systems_.push_back(
        std::make_unique<LowMachEquationSystem>(*this, system));
    }
    else {
      throw std::runtime_error("Realm: unknown equation system " + system.type);
    }
  }
}

Realm::~Realm() = default;

stk::mesh::MetaData& Realm::meta() { return mesh_->meta(); }

stk::mesh::BulkData& Realm::bulk() { return mesh_->bulk(); }

stk::mesh::Field<double>& Realm::coordinates() { return mesh_->coordinates(); }

stk::mesh::Part&
Realm::get_part(const std::string& name)
{
  stk::mesh::Part* part = meta().get_part(name);
  if (part == nullptr) {
    throw std::runtime_error(
      "Realm " + options_.name + ": no part named " + name + " in the mesh");
  }
  return *part;
}

stk::mesh::PartVector
Realm::get_parts(const std::vector<std::string>& names)
{
  stk::mesh::PartVector parts;
  for (const std::string& name : names) {
    parts.push_back(&get_part(name));
  }
  return parts;
}

const LinearSolverOptions&
Realm::linear_solver(const std::string& dof) const
{
  const auto it = options_.solverSpecification.find(dof);
  if (it == options_.solverSpecification.end()) {
    throw std::runtime_error(
      "Realm " + options_.name + ": no linear solver specified for " + dof);
  }
  for (const LinearSolverOptions& solver : simulation_.linearSolvers) {
    if (solver.name == it->second) {
      return solver;
    }
  }
  throw std::runtime_error("Realm: linear solver " + it->second + " not found");
}

void
Realm::setup()
{
  create_mesh();
  setup_parts();
  setup_nodal_fields();
  setup_bc_fields();
  setup_property();
  setup_initial_conditions();
  setup_post_processing();
}

void
Realm::initialize(const double startTime)
{
  populate_mesh();
  compute_geometry();
  evaluate_properties();
  populate_initial_conditions();
  initialize_linear_systems();
  setup_interior_algorithms();
  setup_bc();
  populate_boundary_data(startTime);
  initialize_connectivity();
  initial_work();
  initialize_post_processing(startTime);
  create_output_mesh(startTime);

  MareXEnv::self().marexOutputP0()
    << "Realm " << options_.name << ": initialized, "
    << interiorParts_.size() << " interior part(s), "
    << wallSideBlocks_.size() << " wall sideblock(s), "
    << openSideBlocks_.size() << " open sideblock(s), "
    << inflowSideBlocks_.size() << " inflow sideblock(s), "
    << symmetrySideBlocks_.size() << " symmetry sideblock(s)" << std::endl;
}

void
Realm::create_mesh()
{
  MareXEnv::self().marexOutputP0()
    << "Realm " << options_.name << ": reading " << options_.meshFile
    << std::endl;
  mesh_ = std::make_unique<Mesh>(comm_, options_.meshFile);
}

void
Realm::setup_parts()
{
  // Interior parts: the material property targets.
  interiorParts_ = get_parts(options_.materialProperties.targetNames);
  if (interiorParts_.empty()) {
    throw std::runtime_error(
      "Realm " + options_.name + ": material_properties needs a target_name");
  }

  // Boundary parts: the sideblocks of each boundary condition target; a
  // sideblock belongs to one boundary condition only, of any kind.
  std::map<const stk::mesh::Part*, std::string> owner;
  auto sideBlocks = [&](const auto& bc, auto& list) {
    for (const std::string& name : bc.targetNames) {
      for (stk::mesh::Part* sideBlock : get_part(name).subsets()) {
        const auto [it, inserted] = owner.emplace(sideBlock, bc.name);
        if (!inserted) {
          throw std::runtime_error(
            "Realm " + options_.name + ": sideblock " + sideBlock->name()
            + " is in boundary conditions " + it->second + " and " + bc.name);
        }
        list.emplace_back(sideBlock, &bc);
      }
    }
  };
  for (const WallBoundaryConditionOptions& bc : options_.wallBoundaryConditions) {
    sideBlocks(bc, wallSideBlocks_);
  }
  for (const OpenBoundaryConditionOptions& bc : options_.openBoundaryConditions) {
    sideBlocks(bc, openSideBlocks_);
  }
  for (const InflowBoundaryConditionOptions& bc : options_.inflowBoundaryConditions) {
    sideBlocks(bc, inflowSideBlocks_);
  }
  for (const SymmetryBoundaryConditionOptions& bc :
       options_.symmetryBoundaryConditions) {
    sideBlocks(bc, symmetrySideBlocks_);
  }
}

void
Realm::setup_nodal_fields()
{
  // Geometry owned by the realm.
  dualNodalVolume_ =
    &meta().declare_field<double>(stk::topology::NODE_RANK, "dual_nodal_volume");
  for (stk::mesh::Part* part : interiorParts_) {
    stk::mesh::put_field_on_mesh(*dualNodalVolume_, *part, nullptr);
  }

  for (auto& system : systems_) {
    system->register_nodal_fields(interiorParts_);
  }
}

void
Realm::setup_bc_fields()
{
  for (auto& system : systems_) {
    for (const auto& [sideBlock, bc] : wallSideBlocks_) {
      system->register_wall_bc_fields(*sideBlock, *bc);
    }
    for (const auto& [sideBlock, bc] : openSideBlocks_) {
      system->register_open_bc_fields(*sideBlock, *bc);
    }
    for (const auto& [sideBlock, bc] : inflowSideBlocks_) {
      system->register_inflow_bc_fields(*sideBlock, *bc);
    }
    for (const auto& [sideBlock, bc] : symmetrySideBlocks_) {
      system->register_symmetry_bc_fields(*sideBlock, *bc);
    }
  }
}

void
Realm::setup_property()
{
  for (const auto& [name, value] : options_.materialProperties.constants) {
    materialProperties_.push_back(
      std::make_unique<ConstantMaterialProperty>(meta(), name, value, interiorParts_));
  }
}

void
Realm::setup_initial_conditions()
{
  for (const InitialConditionOptions& ic : options_.initialConditions) {
    const stk::mesh::PartVector icParts = get_parts(ic.targetNames);
    for (const auto& [name, value] : ic.values) {
      initialConditions_.push_back(
        std::make_unique<ConstantInitialCondition>(meta(), name, value, icParts));
    }
    for (const auto& [name, values] : ic.vectorValues) {
      initialConditions_.push_back(
        std::make_unique<ConstantInitialCondition>(meta(), name, values, icParts));
    }
    for (const auto& [name, function] : ic.userFunctions) {
      initialConditions_.push_back(std::make_unique<UserFunctionInitialCondition>(
        *this, name, function, icParts, simulation_.timeIntegrator.startTime));
    }
  }
}

void
Realm::setup_post_processing()
{
  if (!options_.solutionNorm.targetNames.empty()) {
    solutionNorm_ = std::make_unique<SolutionNormPostProcessing>(
      *this, options_.solutionNorm, get_parts(options_.solutionNorm.targetNames));
  }
}

void
Realm::populate_mesh()
{
  mesh_->populate();

  // Locally owned entities summed over ranks: shared nodes count once.
  std::vector<size_t> counts;
  stk::mesh::comm_mesh_counts(bulk(), counts);
  MareXEnv::self().marexOutputP0()
    << "Realm " << options_.name << ": "
    << counts[stk::topology::ELEMENT_RANK] << " elements, "
    << counts[stk::topology::NODE_RANK] << " nodes" << std::endl;
}

void
Realm::compute_geometry()
{
  // Dual nodal volume, on the device.
  ComputeNodalVolumeDriver volumeDriver(bulk(), *dualNodalVolume_);
  for (stk::mesh::Part* part : interiorParts_) {
    volumeDriver.add_algorithm<ComputeNodalVolumeScvElemAlg>(
      INTERIOR, part, coordinates(), *dualNodalVolume_);
  }
  volumeDriver.execute();
}

void
Realm::evaluate_properties()
{
  for (auto& property : materialProperties_) {
    property->execute();
  }
}

void
Realm::populate_initial_conditions()
{
  for (auto& ic : initialConditions_) {
    ic->execute();
  }
}

void
Realm::initialize_linear_systems()
{
  for (auto& system : systems_) {
    system->initialize_linear_system();
  }
}

void
Realm::setup_interior_algorithms()
{
  for (auto& system : systems_) {
    for (stk::mesh::Part* part : interiorParts_) {
      system->register_interior_algorithm(part);
    }
  }
}

void
Realm::setup_bc()
{
  for (auto& system : systems_) {
    for (const auto& [sideBlock, bc] : wallSideBlocks_) {
      system->register_wall_bc(sideBlock, *bc);
    }
    for (const auto& [sideBlock, bc] : openSideBlocks_) {
      system->register_open_bc(sideBlock, *bc);
    }
    for (const auto& [sideBlock, bc] : inflowSideBlocks_) {
      system->register_inflow_bc(sideBlock, *bc);
    }
    for (const auto& [sideBlock, bc] : symmetrySideBlocks_) {
      system->register_symmetry_bc(sideBlock, *bc);
    }
  }
}

void
Realm::populate_boundary_data(const double startTime)
{
  for (auto& system : systems_) {
    system->populate_boundary_data(startTime);
  }
}

void
Realm::initialize_connectivity()
{
  for (auto& system : systems_) {
    system->initialize_connectivity();
  }
}

void
Realm::initial_work()
{
  MareXEnv::self().marexOutputP0()
    << "Realm " << options_.name << ": processing initial work" << std::endl;

  for (auto& system : systems_) {
    system->initial_work();
  }
}

void
Realm::initialize_post_processing(const double startTime)
{
  if (solutionNorm_) {
    solutionNorm_->initialize(startTime);
  }
}

void
Realm::create_output_mesh(const double startTime)
{
  if (!options_.output.fileName.empty()) {
    mesh_->create_output(options_.output.fileName, options_.output.variables);
    mesh_->write_output(startTime);
  }
}

void
Realm::pre_timestep_work(const double time)
{
  for (auto& system : systems_) {
    system->pre_timestep_work(time);
  }
}

void
Realm::advance()
{
  std::ostream& log = MareXEnv::self().marexOutputP0();
  log << options_.name << "::advance_time_step()\n"
      << "NLI    Name           Linear Iter      Linear Res     NLinear Res    Scaled NLR\n"
      << "---    ----           -----------      ----------     -----------    ----------"
      << std::endl;

  for (int k = 0; k < options_.maxIterations; ++k) {
    log << k + 1 << "/" << options_.maxIterations
        << "    Equation System Iteration" << std::endl;
    for (auto& system : systems_) {
      Kokkos::Timer timer;
      system->solve_and_update();
      Kokkos::fence();
      system->add_time_solve_and_update(timer.seconds());
    }
  }
}

double
Realm::compute_adaptive_time_step()
{
  double timeStep = std::numeric_limits<double>::max();
  for (const auto& system : systems_) {
    timeStep = std::min(timeStep, system->compute_adaptive_time_step());
  }
  return timeStep;
}

double
Realm::provide_mean_norm() const
{
  double sum = 0.0;
  for (const auto& system : systems_) {
    sum += system->provide_norm();
  }
  return systems_.empty() ? 0.0 : sum / systems_.size();
}

void
Realm::dump_timers()
{
  std::ostream& log = MareXEnv::self().marexOutputP0();
  log << "Realm " << options_.name << ": timers over "
      << bulk().parallel_size() << " rank(s)" << std::endl;
  for (const auto& system : systems_) {
    system->dump_timers(log);
  }
}

void
Realm::update_states()
{
  // Every two-state double field, on the device.
  for (stk::mesh::FieldBase* base : meta().get_fields()) {
    if (base->number_of_states() != 2
        || base->state() != stk::mesh::StateNP1
        || base->data_traits().type_info != typeid(double)) {
      continue;
    }
    auto& fieldNp1 = static_cast<stk::mesh::Field<double>&>(*base);
    stk::mesh::field_copy<stk::ngp::DeviceSpace>(
      fieldNp1,
      fieldNp1.field_of_state(stk::mesh::StateN),
      stk::mesh::selectField(fieldNp1),
      stk::ngp::ExecSpace());
  }
}

void
Realm::post_process(const int step, const double time)
{
  if (solutionNorm_) {
    solutionNorm_->execute(step, time);
  }
}

void
Realm::output(const int step, const double time, const bool steady)
{
  if (!options_.output.fileName.empty()
      && (steady || step % options_.output.frequency == 0)) {
    mesh_->write_output(time);
  }
}

} // namespace mare
