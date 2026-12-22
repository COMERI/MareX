/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef USER_FUNCTION_BOUNDARY_DATA_H
#define USER_FUNCTION_BOUNDARY_DATA_H

#include "boundary_data/BoundaryData.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>

#include <string>

// One nodal boundary field on one part from a user function, the (dof, name)
// pair of the input; time dependent if the function is.

namespace mare{

class UserFunctionBoundaryData : public BoundaryData
{
public:

  // Throws for an unknown (dof, name) pair.
  UserFunctionBoundaryData(
    stk::mesh::BulkData& bulk,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& field,
    stk::mesh::Part& part,
    const std::string& dofName,
    const std::string& functionName);

  // field = the function at the node coordinates and time, on the device.
  void execute(const double time) override;

  bool time_dependent() const override { return timeDependent_; }

private:

  stk::mesh::BulkData& bulk_;

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& field_;

  stk::mesh::Part& part_;

  const std::string dofName_;

  const std::string functionName_;

  const bool timeDependent_;
};

} // namespace mare

#endif
