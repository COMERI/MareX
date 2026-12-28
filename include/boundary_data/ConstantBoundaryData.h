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

#include <vector>

// A constant value of one nodal boundary field on one part.

namespace mare{

class ConstantBoundaryData : public BoundaryData
{
public:

  ConstantBoundaryData(
    stk::mesh::Field<double>& field,
    stk::mesh::Part& part,
    const double value);

  // One value per field component.
  ConstantBoundaryData(
    stk::mesh::Field<double>& field,
    stk::mesh::Part& part,
    const std::vector<double>& values);

  // field = value (every component) or values (by component) on the part, on
  // the device.
  void execute(const double time) override;

  bool time_dependent() const override { return false; }

private:

  stk::mesh::Field<double>& field_;

  stk::mesh::Part& part_;

  const std::vector<double> values_;
};

} // namespace mare

#endif
