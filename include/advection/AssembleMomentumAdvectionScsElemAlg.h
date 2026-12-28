/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_ADVECTION_SCS_ELEM_ALG_H
#define ASSEMBLE_MOMENTUM_ADVECTION_SCS_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

struct TimeState;

class LinearSystem;

// Advection and pressure flux of momentum, mdot u_i + p A_i, at each SCS ip
// into the 3x3 block system in residual form, u central. The mass flow
// mdot = (rho u_j - tau (dp/dx_j - G_j p)) A_j is computed on the fly from
// the lagged velocity and G p and the current pressure, so it is the one
// continuity last satisfied; it is held fixed in the matrix and the pressure
// is explicit.
class AssembleMomentumAdvectionScsElemAlg
  : public TopologyDispatch<AssembleMomentumAdvectionScsElemAlg, SolverAlgorithm>
{
public:

  AssembleMomentumAdvectionScsElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& velocityLagged,
    stk::mesh::Field<double>& pressure,
    stk::mesh::Field<double>& dpdxLagged,
    const TimeState& timeState);

  ~AssembleMomentumAdvectionScsElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& velocity_;

  stk::mesh::Field<double>& velocityLagged_;

  stk::mesh::Field<double>& pressure_;

  stk::mesh::Field<double>& dpdxLagged_;

  const TimeState& timeState_;
};

} // namespace mare

#endif
