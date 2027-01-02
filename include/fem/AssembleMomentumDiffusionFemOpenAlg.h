/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_DIFFUSION_FEM_OPEN_ALG_H
#define ASSEMBLE_MOMENTUM_DIFFUSION_FEM_OPEN_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Galerkin viscous flux of momentum at an open boundary, Int w P_il F_l dS with
// F_l = -mu (du_l/dx_j + du_j/dx_l) n_j and P_il = delta_il - n_i n_l: its
// tangential part; the normal stress is the open pressure.
class AssembleMomentumDiffusionFemOpenAlg
  : public TopologyDispatch<
      AssembleMomentumDiffusionFemOpenAlg,
      SolverAlgorithm,
      FemTopologies>
{
public:

  AssembleMomentumDiffusionFemOpenAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& viscosity);

  ~AssembleMomentumDiffusionFemOpenAlg() = default;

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
};

} // namespace mare

#endif
