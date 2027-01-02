/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_DIFFUSION_FEM_PENALTY_WALL_ALG_H
#define ASSEMBLE_DIFFUSION_FEM_PENALTY_WALL_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Weak wall temperature of Galerkin heat conduction, Int w q dS with
//   q = -k dT/dx_j n_j + lambda (T - T_spec),
// lambda = penaltyFactor k / L and 1/L = sum_faceNodes dN/dx_j n_j.
class AssembleDiffusionFemPenaltyWallAlg
  : public TopologyDispatch<
      AssembleDiffusionFemPenaltyWallAlg,
      SolverAlgorithm,
      FemTopologies>
{
public:

  AssembleDiffusionFemPenaltyWallAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& temperature,
    stk::mesh::Field<double>& temperatureBc,
    stk::mesh::Field<double>& conductivity,
    const double penaltyFactor);

  ~AssembleDiffusionFemPenaltyWallAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename FaceTraits, typename ElemTraits>
  void execute_face_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& temperature_;

  stk::mesh::Field<double>& temperatureBc_;

  stk::mesh::Field<double>& conductivity_;

  const double penaltyFactor_;
};

} // namespace mare

#endif
