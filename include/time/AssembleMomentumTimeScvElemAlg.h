/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_TIME_SCV_ELEM_ALG_H
#define ASSEMBLE_MOMENTUM_TIME_SCV_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

struct TimeState;

class LinearSystem;

// Assembles the momentum time term rho du_i/dt (backward Euler) into the 3x3
// block system in residual form. At each SCV integration point, owned by node
// n, with volume V_s and shape functions N_c, for each component i:
//   lhs(n i, c i) += rho_ip V_s N_c / dt
//   rhs[n i]      -= rho_ip V_s (u_i,ip - uold_i,ip) / dt
// with rho, u and uold interpolated from the nodes; u is the velocity's new
// state and uold its old state. The mass is consistent or lumped, chosen at
// construction.
class AssembleMomentumTimeScvElemAlg
  : public TopologyDispatch<AssembleMomentumTimeScvElemAlg, SolverAlgorithm>
{
public:

  AssembleMomentumTimeScvElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& velocity,
    const TimeState& timeState,
    const bool lumpedMass);

  ~AssembleMomentumTimeScvElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& velocityNp1_;

  stk::mesh::Field<double>& velocityN_;

  const TimeState& timeState_;

  const bool lumpedMass_;
};

} // namespace mare

#endif
