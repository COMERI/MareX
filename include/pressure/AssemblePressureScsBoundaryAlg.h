/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_PRESSURE_SCS_BOUNDARY_ALG_H
#define ASSEMBLE_PRESSURE_SCS_BOUNDARY_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Pressure flux of momentum, p_bip A_i, on boundary faces whose pressure is the
// nodal pressure itself (walls, inflows, symmetry planes), in residual form
// into the 3x3 block system. The pressure is interpolated to each face
// integration point and is explicit (right-hand side only); the flux goes to
// the node that owns the point.
// Used by both momentum and the projected nodal pressure gradient.
class AssemblePressureScsBoundaryAlg
  : public TopologyDispatch<AssemblePressureScsBoundaryAlg, SolverAlgorithm>
{
public:

  AssemblePressureScsBoundaryAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& pressure);

  ~AssemblePressureScsBoundaryAlg() = default;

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
