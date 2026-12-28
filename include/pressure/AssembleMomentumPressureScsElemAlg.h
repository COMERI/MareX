/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_PRESSURE_SCS_ELEM_ALG_H
#define ASSEMBLE_MOMENTUM_PRESSURE_SCS_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Pressure flux of momentum, p A_i, at each SCS ip into the 3x3 block system in
// residual form. The pressure is interpolated from the nodes and is explicit
// (right-hand side only). No other interior momentum algorithm assembles it.
class AssembleMomentumPressureScsElemAlg
  : public TopologyDispatch<AssembleMomentumPressureScsElemAlg, SolverAlgorithm>
{
public:

  AssembleMomentumPressureScsElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& pressure);

  ~AssembleMomentumPressureScsElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& pressure_;
};

} // namespace mare

#endif
