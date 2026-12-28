/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_PRESSURE_SCS_OPEN_ALG_H
#define ASSEMBLE_MOMENTUM_PRESSURE_SCS_OPEN_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Pressure flux of momentum through an open boundary, p_bip A_i, in residual
// form into the 3x3 block system. p_bip is the open pressure from
// open_pressure_bip: the specified one (pressure_bc), or where fluid is
// entrained and open_total_pressure_factor is 1, the static part of a total
// pressure, from the lagged velocity as in continuity's mass flow. It is
// explicit (right-hand side only); the flux goes to the node that owns the
// point.
class AssembleMomentumPressureScsOpenAlg
  : public TopologyDispatch<AssembleMomentumPressureScsOpenAlg, SolverAlgorithm>
{
public:

  AssembleMomentumPressureScsOpenAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& velocityLagged,
    stk::mesh::Field<double>& pressureBc,
    stk::mesh::Field<double>& totalPressureFactor);

  ~AssembleMomentumPressureScsOpenAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_face(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& velocityLagged_;

  stk::mesh::Field<double>& pressureBc_;

  stk::mesh::Field<double>& totalPressureFactor_;
};

} // namespace mare

#endif
