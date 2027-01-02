/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_TIME_ADV_DIFF_FEM_ELEM_ALG_H
#define ASSEMBLE_MOMENTUM_TIME_ADV_DIFF_FEM_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

struct TimeState;

// Galerkin momentum: backward-Euler time term with a lumped (lumpedMass, Tet4) or
// consistent mass matrix, advection and viscous stress, in residual form into the 3x3 block system,
//   Int w rho du_i/dt dV - Int dw/dx_j (m_j u_i - tau_ij) dV,
// with the mass flux m_j = rho u_j - tau (dp/dx_j - G_j p) of the lagged velocity
// and G p and the current pressure, the one continuity satisfied. m_j is frozen;
// the div(u) stress, scaled by divUScaling, is explicit. The pressure is the
// pressure algorithms'.
class AssembleMomentumTimeAdvDiffFemElemAlg
  : public TopologyDispatch<
      AssembleMomentumTimeAdvDiffFemElemAlg,
      SolverAlgorithm>
{
public:

  AssembleMomentumTimeAdvDiffFemElemAlg(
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

  ~AssembleMomentumTimeAdvDiffFemElemAlg() = default;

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
