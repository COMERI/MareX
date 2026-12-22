/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef CONSTANT_BOUNDARY_DATA_H
#define CONSTANT_BOUNDARY_DATA_H

#include "boundary_data/BoundaryData.h"

#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>

// A constant value of one nodal boundary field on one part.

namespace mare{

class ConstantBoundaryData : public BoundaryData
{
public:

  ConstantBoundaryData(
    stk::mesh::Field<double>& field,
    stk::mesh::Part& part,
    const double value);

  // field = value on the part, on the device.
  void execute(const double time) override;

  bool time_dependent() const override { return false; }

private:

  stk::mesh::Field<double>& field_;

  stk::mesh::Part& part_;

  const double value_;
};

} // namespace mare

#endif
