/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_ADVECTION_SCS_OPEN_ALG_H
#define ASSEMBLE_MOMENTUM_ADVECTION_SCS_OPEN_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

struct TimeState;

class LinearSystem;

// Advection and pressure flux of momentum through an open boundary,
// mdot u_i + p_bip A_i, in residual form into the 3x3 block system. The mass
// flow is the open one of continuity (with its pressure penalty), computed
// on the fly from the lagged velocity and G p and the current pressure.
// Leaving (mdot > 0) the boundary velocity is advected (implicit); entering,
// the normal velocity mdot/(rho |A|) and the tangential part of the specified
// velocity (open_velocity_bc). p_bip is the open pressure (static, or total
// entering with open_total_pressure_factor 1).
class AssembleMomentumAdvectionScsOpenAlg
  : public TopologyDispatch<AssembleMomentumAdvectionScsOpenAlg, SolverAlgorithm>
{
public:

  AssembleMomentumAdvectionScsOpenAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& velocityLagged,
    stk::mesh::Field<double>& openVelocityBc,
    stk::mesh::Field<double>& pressure,
    stk::mesh::Field<double>& pressureBc,
    stk::mesh::Field<double>& totalPressureFactor,
    stk::mesh::Field<double>& dpdxLagged,
    const TimeState& timeState,
    const double penaltyFactor);

  ~AssembleMomentumAdvectionScsOpenAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename FaceTraits, typename ElemTraits>
  void execute_face_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& velocity_;

  stk::mesh::Field<double>& velocityLagged_;

  stk::mesh::Field<double>& openVelocityBc_;

  stk::mesh::Field<double>& pressure_;

  stk::mesh::Field<double>& pressureBc_;
  stk::mesh::Field<double>& totalPressureFactor_;

  stk::mesh::Field<double>& dpdxLagged_;

  const TimeState& timeState_;

  const double penaltyFactor_;
};

} // namespace mare

#endif
