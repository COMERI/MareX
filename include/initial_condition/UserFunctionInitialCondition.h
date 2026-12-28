/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef USER_FUNCTION_INITIAL_CONDITION_H
#define USER_FUNCTION_INITIAL_CONDITION_H

#include "initial_condition/InitialCondition.h"

#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>

#include <string>

// The initial value of one nodal field on a set of parts from a user
// function, the (dof, name) pair of the input, at the start time.

namespace mare{

class Realm;

class UserFunctionInitialCondition : public InitialCondition
{
public:

  // Throws if the field is not declared on the node rank.
  UserFunctionInitialCondition(
    Realm& realm,
    const std::string& dofName,
    const std::string& functionName,
    const stk::mesh::PartVector& parts,
    const double startTime);

  // Every state, on the device.
  void execute() override;

private:

  Realm& realm_;

  stk::mesh::Field<double>* field_ = nullptr;

  const std::string dofName_;

  const std::string functionName_;

  const stk::mesh::PartVector parts_;

  const double startTime_;
};

} // namespace mare

#endif
