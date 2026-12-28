/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_CONTINUITY_SCS_OPEN_ALG_H
#define ASSEMBLE_CONTINUITY_SCS_OPEN_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

struct TimeState;

class LinearSystem;

// Mass flow through an open boundary, in residual form divided by tau, with
// the specified pressure imposed weakly (penalty):
//   mdot = (rho u_j - tau (dp/dx_j - G_j p)) A_j
//        + penaltyFactor tau (p_bip - p_bc,bip) |A| / L,
// 1/L = sum_faceNodes dN/dx_j A_j / |A|; p_bc,bip is the open pressure
// (static, or total entering with open_total_pressure_factor 1). rho, u and
// G p are interpolated from the
// face nodes, dp/dx is the element's at the point. At each face integration
// point -mdot/tau goes to the right-hand side of the element node that owns
// it and the matrix takes -dN/dx_j A_j plus the face penalty.
class AssembleContinuityScsOpenAlg
  : public TopologyDispatch<AssembleContinuityScsOpenAlg, SolverAlgorithm>
{
public:

  AssembleContinuityScsOpenAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& pressure,
    stk::mesh::Field<double>& pressureBc,
    stk::mesh::Field<double>& totalPressureFactor,
    stk::mesh::Field<double>& dpdx,
    const TimeState& timeState,
    const double penaltyFactor);

  ~AssembleContinuityScsOpenAlg() = default;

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

  stk::mesh::Field<double>& pressure_;

  stk::mesh::Field<double>& pressureBc_;
  stk::mesh::Field<double>& totalPressureFactor_;

  stk::mesh::Field<double>& dpdx_;

  const TimeState& timeState_;

  const double penaltyFactor_;
};

} // namespace mare

#endif
