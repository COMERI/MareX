/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_CONTINUITY_FEM_OPEN_ALG_H
#define ASSEMBLE_CONTINUITY_FEM_OPEN_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

struct TimeState;

// Galerkin continuity at an open boundary divided by tau, 1/tau Int w m_j n_j dS with
//   m_j = rho u_j - tau (dp/dx_j - G_j p) + tau lambda (p - p_open) n_j,
// lambda = penaltyFactor / L, in residual form for the pressure.
class AssembleContinuityFemOpenAlg
  : public TopologyDispatch<
      AssembleContinuityFemOpenAlg,
      SolverAlgorithm,
      FemTopologies>
{
public:

  AssembleContinuityFemOpenAlg(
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

  ~AssembleContinuityFemOpenAlg() = default;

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
