/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_PRESSURE_FEM_BOUNDARY_ALG_H
#define ASSEMBLE_MOMENTUM_PRESSURE_FEM_BOUNDARY_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Galerkin pressure at a boundary, Int w p n_i dS with a nodal field as p,
// explicit: rhs only. It also closes the projected nodal gradient.
class AssembleMomentumPressureFemBoundaryAlg
  : public TopologyDispatch<
      AssembleMomentumPressureFemBoundaryAlg,
      SolverAlgorithm,
      FemTopologies>
{
public:

  AssembleMomentumPressureFemBoundaryAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& pressure);

  ~AssembleMomentumPressureFemBoundaryAlg() = default;

  void initialize_connectivity() override;

  void execute() override;

  // Public because it launches a device lambda (nvcc requirement).
  template <typename Traits>
  void execute_face(
    const stk::mesh::Selector& selector);

private:

  stk::mesh::Field<double>& coordinates_;

  stk::mesh::Field<double>& pressure_;
};

} // namespace mare

#endif
