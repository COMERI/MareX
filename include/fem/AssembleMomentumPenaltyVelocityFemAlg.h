/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_PENALTY_VELOCITY_FEM_ALG_H
#define ASSEMBLE_MOMENTUM_PENALTY_VELOCITY_FEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Weak velocity of Galerkin momentum at walls and inflows, Int w F_i dS with
//   F_i = m_j n_j u_spec,i - tau_ij n_j + lambda (u_i - u_spec,i),
// m_j = rho u_mass,j, lambda = penaltyFactor mu / L and 1/L = sum_faceNodes
// dN/dx_j n_j. The div(u) stress, scaled by divUScaling, is explicit.
class AssembleMomentumPenaltyVelocityFemAlg
  : public TopologyDispatch<
      AssembleMomentumPenaltyVelocityFemAlg,
      SolverAlgorithm,
      FemTopologies>
{
public:

  AssembleMomentumPenaltyVelocityFemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& velocityBc,
    stk::mesh::Field<double>& massVelocityBc,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& viscosity,
    const double penaltyFactor,
    const double divUScaling);

  ~AssembleMomentumPenaltyVelocityFemAlg() = default;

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

  stk::mesh::Field<double>& viscosity_;

  const double penaltyFactor_;

  const double divUScaling_;
};

} // namespace mare

#endif
