/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_TIME_ADV_DIFF_ELEM_ALG_H
#define ASSEMBLE_MOMENTUM_TIME_ADV_DIFF_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

struct TimeState;

class LinearSystem;

// Assembles the momentum time term rho du_i/dt (backward Euler, SCV),
// advection and pressure mdot u_i + p A_i and diffusion -tau_ij A_j (SCS) in
// one element pass into the 3x3 block system, residual form: one gather and
// one sum_into per element. The per-ip physics are the helpers mass_flux_ip,
// momentum_advection_ip, momentum_diffusion_ip and momentum_time_ip; the mass
// flow comes from the lagged velocity and G p and the current pressure. The
// mass is consistent or lumped (shifted shape functions), chosen at
// construction.
class AssembleMomentumTimeAdvDiffElemAlg
  : public TopologyDispatch<AssembleMomentumTimeAdvDiffElemAlg, SolverAlgorithm>
{
public:

  AssembleMomentumTimeAdvDiffElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& viscosity,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& velocityLagged,
    stk::mesh::Field<double>& pressure,
    stk::mesh::Field<double>& dpdxLagged,
    const TimeState& timeState,
    const double divUScaling,
    const bool lumpedMass);

  ~AssembleMomentumTimeAdvDiffElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& viscosity_;

  stk::mesh::Field<double>& velocityNp1_;

  stk::mesh::Field<double>& velocityN_;

  stk::mesh::Field<double>& velocityLagged_;

  stk::mesh::Field<double>& pressure_;

  stk::mesh::Field<double>& dpdxLagged_;

  const TimeState& timeState_;

  const double divUScaling_;

  const bool lumpedMass_;
};

} // namespace mare

#endif
