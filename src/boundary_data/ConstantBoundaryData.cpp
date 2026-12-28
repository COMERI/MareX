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
    values_{value}
{
}

ConstantBoundaryData::ConstantBoundaryData(
  stk::mesh::Field<double>& field,
  stk::mesh::Part& part,
  const std::vector<double>& values)
  : field_(field),
    part_(part),
    values_(values)
{
}

void
ConstantBoundaryData::execute(const double time)
{
  (void)time;
  const stk::mesh::Selector selector =
    stk::mesh::Selector(part_) & stk::mesh::selectField(field_);
  if (values_.size() == 1) {
    stk::mesh::field_fill<stk::ngp::DeviceSpace>(values_[0], field_, selector);
  }
  else {
    for (std::size_t c = 0; c < values_.size(); ++c) {
      stk::mesh::field_fill<stk::ngp::DeviceSpace>(
        values_[c], field_, static_cast<int>(c), selector);
    }
  }
}

} // namespace mare
