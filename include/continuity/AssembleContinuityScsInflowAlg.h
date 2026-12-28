/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_CONTINUITY_SCS_INFLOW_ALG_H
#define ASSEMBLE_CONTINUITY_SCS_INFLOW_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;
struct TimeState;

// Mass flow of continuity through an inflow, or a wall (blowing), from the
// boundary face alone: mdot / tau, mdot = (rho u_j,spec)_bip A_j with rho u_j
// interpolated from the face nodes, is subtracted from the right-hand side of
// the face node that owns each integration point; tau, the time step, is
// divided out as in the interior. The flow is specified, so there are no
// matrix entries.
class AssembleContinuityScsInflowAlg
  : public TopologyDispatch<AssembleContinuityScsInflowAlg, SolverAlgorithm>
{
public:

  AssembleContinuityScsInflowAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& velocityBc,
    const TimeState& timeState);

  ~AssembleContinuityScsInflowAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_face(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& velocityBc_;

  const TimeState& timeState_;
};

} // namespace mare

#endif
