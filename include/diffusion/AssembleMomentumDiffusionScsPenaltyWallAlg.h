/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_DIFFUSION_SCS_PENALTY_WALL_ALG_H
#define ASSEMBLE_MOMENTUM_DIFFUSION_SCS_PENALTY_WALL_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Imposes a specified wall velocity weakly through the face's element, in
// residual form, into the 3x3 block system. At each integration point of a
// boundary face the outward viscous flux of each component
//   intFlux_i = -tau_ij A_j + lambda (u_i,bip - u_i,spec,bip) |A|,
//   tau_ij = mu (du_i/dx_j + du_j/dx_i) - 2/3 mu div(u) delta_ij,
// at the current velocity is subtracted from the right-hand side of the
// element node that owns the point, and its derivative added to the matrix;
// the div(u) part, scaled by divUScaling, is explicit. Gradients are the
// element's at the point, u_bip and mu are interpolated from the face nodes,
// and lambda = penaltyFactor * mu / L with 1/L = sum_faceNodes dN/dx_j A_j / |A|.
// The specified velocity is a nodal vector field interpolated to the face
// integration points. The parts share one face:element topology pair, checked
// by the topology dispatch.
class AssembleMomentumDiffusionScsPenaltyWallAlg
  : public TopologyDispatch<AssembleMomentumDiffusionScsPenaltyWallAlg, SolverAlgorithm>
{
public:

  AssembleMomentumDiffusionScsPenaltyWallAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& velocityBc,
    stk::mesh::Field<double>& viscosity,
    const double penaltyFactor,
    const double divUScaling);

  ~AssembleMomentumDiffusionScsPenaltyWallAlg() = default;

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

  stk::mesh::Field<double>& viscosity_;

  const double penaltyFactor_;

  const double divUScaling_;
};

} // namespace mare

#endif
