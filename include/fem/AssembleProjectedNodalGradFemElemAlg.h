/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_PROJECTED_NODAL_GRAD_FEM_ELEM_ALG_H
#define ASSEMBLE_PROJECTED_NODAL_GRAD_FEM_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Galerkin projected nodal gradient G_j q with the consistent mass matrix,
//   -Int dw/dx_j q dV - Int w G_j q dV,
// interior part, in residual form for the gradient (3x3 block system).
class AssembleProjectedNodalGradFemElemAlg
  : public TopologyDispatch<
      AssembleProjectedNodalGradFemElemAlg,
      SolverAlgorithm,
      FemTopologies>
{
public:

  AssembleProjectedNodalGradFemElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& scalarQ,
    stk::mesh::Field<double>& gradient);

  ~AssembleProjectedNodalGradFemElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& scalarQ_;

  stk::mesh::Field<double>& gradient_;
};

} // namespace mare

#endif
