/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_SCS_SYMMETRY_ALG_H
#define ASSEMBLE_MOMENTUM_SCS_SYMMETRY_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Viscous flux of momentum at a symmetry plane, in residual form, into the 3x3
// block system: the normal part of the full viscous stress,
//   F_i = n_i n_l F_l,
//   F_l = -mu (du_l/dx_j + du_j/dx_l) A_j + 2/3 mu div(u) A_l,
// so the tangential viscous stress is zero. No mass crosses the plane and there
// is no penalty: u_n = 0 follows from continuity, which has no flux here.
// At each face integration point F_i at the current velocity is subtracted
// from the right-hand side of the element node that owns the point, and its
// derivative added to the matrix; the div(u) part, scaled by divUScaling, is
// explicit. Gradients are the element's at the point, and mu is interpolated
// from the face nodes. The parts share one face:element topology pair, checked
// by the topology dispatch.
class AssembleMomentumScsSymmetryAlg
  : public TopologyDispatch<AssembleMomentumScsSymmetryAlg, SolverAlgorithm>
{
public:

  AssembleMomentumScsSymmetryAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& viscosity,
    const double divUScaling);

  ~AssembleMomentumScsSymmetryAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename FaceTraits, typename ElemTraits>
  void execute_face_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& velocity_;

  stk::mesh::Field<double>& viscosity_;

  const double divUScaling_;
};

} // namespace mare

#endif
