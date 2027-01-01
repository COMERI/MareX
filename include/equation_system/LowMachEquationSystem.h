/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef LOW_MACH_EQUATION_SYSTEM_H
#define LOW_MACH_EQUATION_SYSTEM_H

#include "equation_system/EquationSystem.h"

#include <iosfwd>
#include <memory>

// The low-Mach equation set: a container of segregated systems (momentum and
// continuity), each with its own linear system, solved in turn each nonlinear
// iteration. With solve_continuity: no, continuity is not solved and the initial
// pressure is kept. It holds no linear system itself; the realm's calls are
// forwarded to its systems.

namespace mare{

class ComputeCourantReynoldsScsElemAlg;
class ContinuityEquationSystem;
class MomentumEquationSystem;

class LowMachEquationSystem : public EquationSystem
{
public:

  LowMachEquationSystem(Realm& realm, const EquationSystemOptions& options);

  ~LowMachEquationSystem() override;

  void register_nodal_fields(const stk::mesh::PartVector& parts) override;

  void register_wall_bc_fields(
    stk::mesh::Part& part,
    const WallBoundaryConditionOptions& bc) override;

  void register_open_bc_fields(
    stk::mesh::Part& part,
    const OpenBoundaryConditionOptions& bc) override;

  void register_inflow_bc_fields(
    stk::mesh::Part& part,
    const InflowBoundaryConditionOptions& bc) override;

  void register_symmetry_bc_fields(
    stk::mesh::Part& part,
    const SymmetryBoundaryConditionOptions& bc) override;

  void initialize_linear_system() override;

  void register_interior_algorithm(stk::mesh::Part* part) override;

  void register_wall_bc(
    stk::mesh::Part* part,
    const WallBoundaryConditionOptions& bc) override;

  void register_open_bc(
    stk::mesh::Part* part,
    const OpenBoundaryConditionOptions& bc) override;

  void register_inflow_bc(
    stk::mesh::Part* part,
    const InflowBoundaryConditionOptions& bc) override;

  void register_symmetry_bc(
    stk::mesh::Part* part,
    const SymmetryBoundaryConditionOptions& bc) override;

  void populate_boundary_data(const double time) override;

  void initialize_connectivity() override;

  void initial_work() override;

  void pre_timestep_work(const double time) override;

  void solve_and_update() override;

  // The time step scaled toward the realm's target Courant number, evaluated
  // with the current velocity, by at most its change factor.
  double compute_adaptive_time_step() override;

  double provide_norm() const override;

  void dump_timers(std::ostream& log) const override;

private:

  // velocity_lagged = velocity and dpdx_lagged = dpdx: the fields of the mass
  // flow continuity last satisfied.
  void copy_lagged();

  // Element Courant and cell Reynolds numbers of the current velocity and time
  // step; their global min and max to the log.
  void compute_courant_reynolds();

  // True until the first solve of the run.
  bool isInit_ = true;

  std::unique_ptr<MomentumEquationSystem> momentum_;

  std::unique_ptr<ContinuityEquationSystem> continuity_;

  std::unique_ptr<ComputeCourantReynoldsScsElemAlg> courantReynolds_;

  stk::mesh::Field<double>* elementCourant_ = nullptr;

  stk::mesh::Field<double>* elementReynolds_ = nullptr;
};

} // namespace mare

#endif
