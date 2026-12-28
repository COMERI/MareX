/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef COMPUTE_COURANT_REYNOLDS_SCS_ELEM_ALG_H
#define COMPUTE_COURANT_REYNOLDS_SCS_ELEM_ALG_H

#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

struct TimeState;

// Element Courant and cell Reynolds numbers: the max over the SCS ips of
// |u.dx| dt/|dx|^2 and |u.dx|/nu, dx between the ip's left and right nodes.
class ComputeCourantReynoldsScsElemAlg
  : public TopologyDispatch<ComputeCourantReynoldsScsElemAlg>
{
public:

  ComputeCourantReynoldsScsElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& viscosity,
    stk::mesh::Field<double>& elementCourant,
    stk::mesh::Field<double>& elementReynolds,
    const TimeState& timeState);

  ~ComputeCourantReynoldsScsElemAlg() = default;

  // Fills the element fields, then the global min and max of each.
  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

  double min_courant() const { return minCourant_; }
  double max_courant() const { return maxCourant_; }
  double min_reynolds() const { return minReynolds_; }
  double max_reynolds() const { return maxReynolds_; }

private:

  stk::mesh::Field<double>& coordinates_;
  stk::mesh::Field<double>& velocity_;
  stk::mesh::Field<double>& density_;
  stk::mesh::Field<double>& viscosity_;
  stk::mesh::Field<double>& elementCourant_;
  stk::mesh::Field<double>& elementReynolds_;
  const TimeState& timeState_;

  double minCourant_ = 0.0;
  double maxCourant_ = 0.0;
  double minReynolds_ = 0.0;
  double maxReynolds_ = 0.0;
};

} // namespace mare

#endif
