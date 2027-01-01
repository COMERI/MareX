/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "user_function/NodalUserFunction.h"

#include "user_function/SteadyThermal3dFunction.h"
#include "user_function/PoiseuilleChannelFunction.h"
#include "user_function/PoiseuillePipeFunction.h"

#include <Kokkos_Core.hpp>

#include <stk_mesh/base/NgpForEachEntity.hpp>
#include <stk_mesh/base/GetNgpMesh.hpp>
#include <stk_mesh/base/NgpMesh.hpp>
#include <stk_mesh/base/NgpTypes.hpp>

#include <stdexcept>
#include <string>

namespace mare{
namespace{

template <typename Function>
void fill_nodal(
  stk::mesh::BulkData& bulk,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& field,
  const stk::mesh::Selector& selector,
  const double time)
{
  constexpr int numComponents = Function::numComponents;

  if (static_cast<int>(field.max_size()) != numComponents) {
    throw std::runtime_error(
      "fill_nodal_user_function: field " + field.name() + " has "
      + std::to_string(field.max_size()) + " components, the function "
      + std::to_string(numComponents));
  }

  stk::mesh::NgpMesh& ngpMesh = stk::mesh::get_updated_ngp_mesh(bulk);

  auto coordinatesData =
    coordinates.data<
      stk::mesh::ReadOnly,
      stk::ngp::DeviceSpace>();

  // Partial write: only the selected nodes.
  auto fieldData =
    field.data<
      stk::mesh::ReadWrite,
      stk::ngp::DeviceSpace>();

  stk::mesh::for_each_entity_run(
    ngpMesh,
    stk::topology::NODE_RANK,
    selector & stk::mesh::selectField(field),
    KOKKOS_LAMBDA(const stk::mesh::FastMeshIndex& index) {
      auto coord = coordinatesData.entity_values(index);
      const double x[3] = {
        coord(stk::mesh::ComponentIdx(0)),
        coord(stk::mesh::ComponentIdx(1)),
        coord(stk::mesh::ComponentIdx(2))};

      double values[numComponents];
      Function::evaluate(x, time, values);

      auto value = fieldData.entity_values(index);
      for (int c = 0; c < numComponents; ++c) {
        value(stk::mesh::ComponentIdx(c)) = values[c];
      }
    });
}

// Calls action(Function{}) with the struct of the (dof, name) pair; the only
// place that maps names to functions.
template <typename Action>
void with_user_function(
  const std::string& dofName,
  const std::string& functionName,
  Action&& action)
{
  if (dofName == "temperature" && functionName == "steady_3d_thermal") {
    action(SteadyThermal3dTemperature{});
  }
  else if (dofName == "velocity" && functionName == "poiseuille_pipe") {
    action(PoiseuillePipeVelocity{});
  }
  else if (dofName == "velocity" && functionName == "poiseuille_channel") {
    action(PoiseuilleChannelVelocity{});
  }
  else if (dofName == "pressure" && functionName == "poiseuille_pipe") {
    action(PoiseuillePipePressure{});
  }
  else {
    throw std::runtime_error(
      "user function: unknown user function '" + functionName + "' for "
      + dofName);
  }
}

} // namespace

void fill_nodal_user_function(
  const std::string& dofName,
  const std::string& functionName,
  stk::mesh::BulkData& bulk,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& field,
  const stk::mesh::Selector& selector,
  const double time)
{
  with_user_function(dofName, functionName, [&](auto function) {
    fill_nodal<decltype(function)>(bulk, coordinates, field, selector, time);
  });
}

bool user_function_is_time_dependent(
  const std::string& dofName,
  const std::string& functionName)
{
  bool timeDependent = false;
  with_user_function(dofName, functionName, [&](auto function) {
    timeDependent = decltype(function)::timeDependent;
  });
  return timeDependent;
}

int user_function_num_components(
  const std::string& dofName,
  const std::string& functionName)
{
  int numComponents = 0;
  with_user_function(dofName, functionName, [&](auto function) {
    numComponents = decltype(function)::numComponents;
  });
  return numComponents;
}

} // namespace mare
