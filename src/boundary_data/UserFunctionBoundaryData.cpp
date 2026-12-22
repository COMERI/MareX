/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "boundary_data/UserFunctionBoundaryData.h"

#include "user_function/NodalUserFunction.h"

#include <stk_mesh/base/Selector.hpp>

namespace mare{

UserFunctionBoundaryData::UserFunctionBoundaryData(
  stk::mesh::BulkData& bulk,
  stk::mesh::Field<double>& coordinates,
  stk::mesh::Field<double>& field,
  stk::mesh::Part& part,
  const std::string& dofName,
  const std::string& functionName)
  : bulk_(bulk),
    coordinates_(coordinates),
    field_(field),
    part_(part),
    dofName_(dofName),
    functionName_(functionName),
    timeDependent_(user_function_is_time_dependent(dofName, functionName))
{
}

void
UserFunctionBoundaryData::execute(const double time)
{
  fill_nodal_user_function(
    dofName_, functionName_, bulk_, coordinates_, field_,
    stk::mesh::Selector(part_), time);
}

} // namespace mare
