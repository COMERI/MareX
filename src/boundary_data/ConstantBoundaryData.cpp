/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "boundary_data/ConstantBoundaryData.h"

#include <stk_mesh/base/FieldBLAS.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

ConstantBoundaryData::ConstantBoundaryData(
  stk::mesh::Field<double>& field,
  stk::mesh::Part& part,
  const double value)
  : field_(field),
    part_(part),
    value_(value)
{
}

void
ConstantBoundaryData::execute(const double time)
{
  (void)time;
  stk::mesh::field_fill<stk::ngp::DeviceSpace>(
    value_, field_, stk::mesh::Selector(part_) & stk::mesh::selectField(field_));
}

} // namespace mare
