/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "initial_condition/UserFunctionInitialCondition.h"

#include "simulation/Realm.h"
#include "user_function/NodalUserFunction.h"

#include <stk_mesh/base/FieldState.hpp>
#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <stdexcept>

namespace mare{

UserFunctionInitialCondition::UserFunctionInitialCondition(
  Realm& realm,
  const std::string& dofName,
  const std::string& functionName,
  const stk::mesh::PartVector& parts,
  const double startTime)
  : realm_(realm),
    field_(realm.meta().get_field<double>(stk::topology::NODE_RANK, dofName)),
    dofName_(dofName),
    functionName_(functionName),
    parts_(parts),
    startTime_(startTime)
{
  if (field_ == nullptr) {
    throw std::runtime_error(
      "UserFunctionInitialCondition: " + dofName
      + " is not a field of any equation system");
  }
}

void
UserFunctionInitialCondition::execute()
{
  // Every state, on the device, so an old state starts equal to the new one.
  for (unsigned state = 0; state < field_->number_of_states(); ++state) {
    fill_nodal_user_function(
      dofName_, functionName_, realm_.bulk(), realm_.coordinates(),
      field_->field_of_state(static_cast<stk::mesh::FieldState>(state)),
      stk::mesh::selectUnion(parts_), startTime_);
  }
}

} // namespace mare
