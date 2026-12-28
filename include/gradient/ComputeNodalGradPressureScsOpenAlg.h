/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef COMPUTE_NODAL_GRAD_PRESSURE_SCS_OPEN_ALG_H
#define COMPUTE_NODAL_GRAD_PRESSURE_SCS_OPEN_ALG_H

#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>
#include <vector>

namespace mare{

// Open-boundary closure of the projected nodal pressure gradient: at each
// face integration point the open pressure (static, or total entering with
// open_total_pressure_factor 1; from pressure_bc, rho and u at the point)
// times the area vector, added to
// the gradient of the node that owns the point and divided by its dual
// volume.
class ComputeNodalGradPressureScsOpenAlg
  : public TopologyDispatch<ComputeNodalGradPressureScsOpenAlg>
{
public:

  ComputeNodalGradPressureScsOpenAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& dualNodalVolume,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& pressureBc,
    stk::mesh::Field<double>& totalPressureFactor,
    stk::mesh::Field<double>& dpdx);

  ~ComputeNodalGradPressureScsOpenAlg() = default;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_face(
    const stk::mesh::Selector& selector);

private:

  // Field data is accessed and modified in the execution space used by this
  // algorithm (host execution space for CPU builds, device execution space for
  // GPU builds). The corresponding memory space is HostSpace or DeviceSpace,
  // respectively. Synchronization between host and device is intentionally
  // managed by the caller. Callers must synchronize before accessing the fields
  // from a different execution space, including host-side output or subsequent
  // host-only algorithms.

  stk::mesh::Field<double>& coordinates_;
  stk::mesh::Field<double>& dualNodalVolume_;
  stk::mesh::Field<double>& density_;
  stk::mesh::Field<double>& velocity_;
  stk::mesh::Field<double>& pressureBc_;
  stk::mesh::Field<double>& totalPressureFactor_;
  stk::mesh::Field<double>& dpdx_;
};

} // namespace mare

#endif
