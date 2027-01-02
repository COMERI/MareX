/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_FEM_SYMMETRY_ALG_H
#define ASSEMBLE_MOMENTUM_FEM_SYMMETRY_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Galerkin viscous flux of momentum at a symmetry plane, Int w n_i n_l F_l dS with
//   F_l = -mu (du_l/dx_j + du_j/dx_l) n_j + 2/3 mu div(u) n_l:
// its normal part only, with no penalty and no mass flow. The div(u) part, scaled by
// divUScaling, is explicit.
class AssembleMomentumFemSymmetryAlg
  : public TopologyDispatch<
      AssembleMomentumFemSymmetryAlg,
      SolverAlgorithm,
      FemTopologies>
{
public:

  AssembleMomentumFemSymmetryAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& viscosity,
    const double divUScaling);

  ~AssembleMomentumFemSymmetryAlg() = default;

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
