/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_BODY_FORCE_SCV_ELEM_ALG_H
#define ASSEMBLE_MOMENTUM_BODY_FORCE_SCV_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <array>

namespace mare{

class LinearSystem;

// Assembles a constant body force f (force per unit volume) into the
// momentum rhs of the 3x3 block system: at each SCV integration point
// rhs[n, i] += f_i V_s for each volume s it serves. The force does not depend
// on the velocity, so there is no lhs.
class AssembleMomentumBodyForceScvElemAlg
  : public TopologyDispatch<AssembleMomentumBodyForceScvElemAlg, SolverAlgorithm>
{
public:

  AssembleMomentumBodyForceScvElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    const std::array<double, 3>& bodyForce);

  ~AssembleMomentumBodyForceScvElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  const std::array<double, 3> bodyForce_;
};

} // namespace mare

#endif
