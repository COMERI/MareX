/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_PENALTY_VELOCITY_SCS_ALG_H
#define ASSEMBLE_MOMENTUM_PENALTY_VELOCITY_SCS_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Imposes a specified velocity weakly at a wall or an inflow through the
// face's element, in residual form, into the 3x3 block system. At each
// integration point of a boundary face the outward flux of each component
//   intFlux_i = mdot u_i,spec,bip + p_bip A_i - tau_ij A_j
//               + lambda (u_i,bip - u_i,spec,bip) |A|,
//   mdot   = (rho u_j,mass)_bip A_j,
//   tau_ij = mu (du_i/dx_j + du_j/dx_i) - 2/3 mu div(u) delta_ij,
// at the current velocity is subtracted from the right-hand side of the
// element node that owns the point, and its derivative added to the matrix;
// the pressure and the div(u) part, scaled by divUScaling, are explicit.
// Gradients are the
// element's at the point, the other quantities are interpolated from the face
// nodes (rho u_j,mass as a product), and lambda = penaltyFactor * mu / L with
// 1/L = sum_faceNodes dN/dx_j A_j / |A|.
// velocityBc is the specified velocity and massVelocityBc the velocity that
// carries mass through the boundary: the specified one at an inflow, zero at a
// wall without blowing. With mdot < 0 the advection equals
// mdot u_i,bip + |mdot| (u_i,bip - u_i,spec,bip), an advective penalty. The
// parts share one face:element topology pair, checked by the topology
// dispatch.
class AssembleMomentumPenaltyVelocityScsAlg
  : public TopologyDispatch<AssembleMomentumPenaltyVelocityScsAlg, SolverAlgorithm>
{
public:

  AssembleMomentumPenaltyVelocityScsAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& velocityBc,
    stk::mesh::Field<double>& massVelocityBc,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& pressure,
    stk::mesh::Field<double>& viscosity,
    const double penaltyFactor,
    const double divUScaling);

  ~AssembleMomentumPenaltyVelocityScsAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename FaceTraits, typename ElemTraits>
  void execute_face_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& velocity_;

  stk::mesh::Field<double>& velocityBc_;

  stk::mesh::Field<double>& massVelocityBc_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& pressure_;

  stk::mesh::Field<double>& viscosity_;

  const double penaltyFactor_;

  const double divUScaling_;
};

} // namespace mare

#endif
