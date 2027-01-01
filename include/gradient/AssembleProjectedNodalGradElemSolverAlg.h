/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_PROJECTED_NODAL_GRAD_ELEM_SOLVER_ALG_H
#define ASSEMBLE_PROJECTED_NODAL_GRAD_ELEM_SOLVER_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Interior of the projected nodal gradient G_j q of a scalar q, in residual form
// into the 3x3 block system of
//   Int_S q n_j dS - Int_V G_j q dV = 0
// with the consistent mass matrix. For each component j:
//   each SCS ip, area A_j, left and right nodes:  rhs[l j] -= q_ip A_j
//                                                 rhs[r j] += q_ip A_j
//   each SCV ip, volume V, owned by node n:   lhs(n j, c j) -= V N_c
//                                             rhs[n j]      += V G_j q_ip
// Boundary faces close the surface term with their own algorithms. The matrix
// is minus the mass matrix, so the solver cannot be CG.
class AssembleProjectedNodalGradElemSolverAlg
  : public TopologyDispatch<AssembleProjectedNodalGradElemSolverAlg, SolverAlgorithm>
{
public:

  AssembleProjectedNodalGradElemSolverAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& scalarQ,
    stk::mesh::Field<double>& dqdx);

  ~AssembleProjectedNodalGradElemSolverAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& scalarQ_;

  stk::mesh::Field<double>& dqdx_;
};

} // namespace mare

#endif
