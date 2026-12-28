/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_DIFFUSION_SCS_ELEM_ALG_H
#define ASSEMBLE_MOMENTUM_DIFFUSION_SCS_ELEM_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Assembles the viscous term -div(tau) of momentum into the 3x3 block linear
// system in residual form: the SCS viscous operator into the matrix and minus
// the SCS viscous fluxes at the current velocity into the right-hand side.
// tau is the full stress, the nodal viscosity is interpolated to the SCS
// integration points, and the div(u) part, scaled by divUScaling, is explicit.
class AssembleMomentumDiffusionScsElemAlg
  : public TopologyDispatch<AssembleMomentumDiffusionScsElemAlg, SolverAlgorithm>
{
public:

  AssembleMomentumDiffusionScsElemAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& velocity,
    stk::mesh::Field<double>& viscosity,
    const double divUScaling);

  ~AssembleMomentumDiffusionScsElemAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_element(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& velocity_;

  stk::mesh::Field<double>& viscosity_;

  const double divUScaling_;
};

} // namespace mare

#endif
