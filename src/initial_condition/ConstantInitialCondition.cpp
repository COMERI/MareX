/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "initial_condition/ConstantInitialCondition.h"

#include <stk_mesh/base/FieldState.hpp>
#include <stk_mesh/base/FieldBLAS.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <stdexcept>

namespace mare{

namespace {

stk::mesh::Field<double>&
get_nodal_field(stk::mesh::MetaData& meta, const std::string& fieldName)
{
  stk::mesh::Field<double>* field =
    meta.get_field<double>(stk::topology::NODE_RANK, fieldName);
  if (field == nullptr) {
    throw std::runtime_error(
      "ConstantInitialCondition: " + fieldName + " is not a field of any equation system");
  }
  return *field;
}

} // namespace

ConstantInitialCondition::ConstantInitialCondition(
  stk::mesh::MetaData& meta,
  const std::string& fieldName,
  const double value,
  const stk::mesh::PartVector& parts)
  : field_(get_nodal_field(meta, fieldName)),
    values_{value},
    parts_(parts)
{
}

ConstantInitialCondition::ConstantInitialCondition(
  stk::mesh::MetaData& meta,
  const std::string& fieldName,
  const std::vector<double>& values,
  const stk::mesh::PartVector& parts)
  : field_(get_nodal_field(meta, fieldName)),
    values_(values),
    parts_(parts)
{
}

void
ConstantInitialCondition::execute()
{
  // Every state, on the device, so an old state starts equal to the new one.
  for (unsigned state = 0; state < field_.number_of_states(); ++state) {
    stk::mesh::Field<double>& stateField =
      field_.field_of_state(static_cast<stk::mesh::FieldState>(state));
    const stk::mesh::Selector selector =
      stk::mesh::selectUnion(parts_) & stk::mesh::selectField(stateField);
    if (values_.size() == 1) {
      stk::mesh::field_fill<stk::ngp::DeviceSpace>(values_[0], stateField, selector);
    }
    else {
      for (std::size_t c = 0; c < values_.size(); ++c) {
        stk::mesh::field_fill<stk::ngp::DeviceSpace>(
          values_[c], stateField, static_cast<int>(c), selector);
      }
    }
  }
}

} // namespace mare
