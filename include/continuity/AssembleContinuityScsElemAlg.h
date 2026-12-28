/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_CONTINUITY_SCS_ELEM_ALG_H
#define ASSEMBLE_CONTINUITY_SCS_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

struct TimeState;

class LinearSystem;

// Assembles div(rho u) = 0 in residual form, divided by tau: at each SCS ip
// the mass flow mdot = (rho u_j - tau (dp/dx_j - G_j p)) A_j, computed on the
// fly from nodal rho, u, p and the projected gradient G p, gives the
// right-hand side -mdot/tau and the matrix d(mdot/tau)/dp = -dN/dx_j A_j, a
// Laplacian that does not depend on tau.
class AssembleContinuityScsElemAlg
  : public TopologyDispatch<AssembleContinuityScsElemAlg, SolverAlgorithm>
{
public:

  AssembleContinuityScsElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& density,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& pressure,
    stk::mesh::Field<double>& dpdx,
    const TimeState& timeState);

  ~AssembleContinuityScsElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& density_;

  stk::mesh::Field<double>& velocity_;

  stk::mesh::Field<double>& pressure_;

  stk::mesh::Field<double>& dpdx_;

  const TimeState& timeState_;
};

} // namespace mare

#endif
