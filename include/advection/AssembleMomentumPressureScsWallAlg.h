/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ASSEMBLE_MOMENTUM_PRESSURE_SCS_WALL_ALG_H
#define ASSEMBLE_MOMENTUM_PRESSURE_SCS_WALL_ALG_H

#include "algorithm/SolverAlgorithm.h"
#include "algorithm/TopologyDispatch.h"

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>
#include <stk_mesh/base/Selector.hpp>

namespace mare{

class LinearSystem;

// Pressure flux of momentum through a wall, p_bip A_i, from the boundary face
// alone, into the 3x3 block system: subtracted from the right-hand side of
// the face node that owns each integration point, p interpolated from the
// face nodes. It closes the pressure surface integral of the advection
// flux; the pressure is explicit (no matrix entries).
class AssembleMomentumPressureScsWallAlg
  : public TopologyDispatch<AssembleMomentumPressureScsWallAlg, SolverAlgorithm>
{
public:

  AssembleMomentumPressureScsWallAlg(
    stk::mesh::BulkData& bulk,
    stk::mesh::Part* part,
    LinearSystem& linsys,
    stk::mesh::Field<double>& coordinates,
    stk::mesh::Field<double>& pressure);

  ~AssembleMomentumPressureScsWallAlg() = default;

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
