/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_PSTAB_FEM_ELEM_ALG_H
#define ASSEMBLE_MOMENTUM_PSTAB_FEM_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

struct TimeState;

// Galerkin Int w tau (dp/dx_j - G_j p) du_i/dx_j dV of momentum, in residual form.
// Advection carries u_i with rho u_j - tau (dp/dx_j - G_j p); with this term the
// carrier is the nodal rho u_j. Same current pressure and lagged G p as advection;
// the coefficient is frozen.
class AssembleMomentumPstabFemElemAlg
  : public TopologyDispatch<
      AssembleMomentumPstabFemElemAlg,
      SolverAlgorithm>
{
public:

  AssembleMomentumPstabFemElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& pressure,
    stk::mesh::Field<double>& dpdxLagged,
    const TimeState& timeState);

  ~AssembleMomentumPstabFemElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& velocity_;

  stk::mesh::Field<double>& pressure_;

  stk::mesh::Field<double>& dpdxLagged_;

  const TimeState& timeState_;
};

} // namespace mare

#endif
