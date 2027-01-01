/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef EQUATION_SYSTEM_H
#define EQUATION_SYSTEM_H

#include "input/InputOptions.h"

#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/Part.hpp>

#include <iosfwd>
#include <limits>
#include <memory>
#include <string>
#include <vector>

// One set of equations and its linear system. The base owns the linear
// system, its solver algorithm driver, the node-to-row field and the
// nonlinear iterations; a derived system declares its fields (its solution
// through register_solution) and registers its algorithms on driver_. The
// Realm calls the methods in this order:
//   before the mesh is populated:
//     register_nodal_fields(parts)          interior parts
//     register_wall_bc_fields(part, bc)     each wall sideblock
//   after:
//     initialize_linear_system()
//     register_interior_algorithm(part)     each interior part
//     register_wall_bc(part, bc)            each wall sideblock
//     populate_boundary_data(time)          every boundary data, start time
//     initialize_connectivity()
//     initial_work()                        before the initial output
//   each time step:
//     compute_adaptive_time_step()          sets the step, if adaptive
//     pre_timestep_work(time)               at the new time
//     solve_and_update()                    each outer iteration
//     provide_norm()                        for the log and regression tests

namespace mare{

class BoundaryData;
class LinearSolver;
class LinearSystem;
class Realm;
class SolverAlgDriver;

class EquationSystem
{
public:

  EquationSystem(Realm& realm, const EquationSystemOptions& options);

  virtual ~EquationSystem();

  virtual void register_nodal_fields(const stk::mesh::PartVector& parts) = 0;

  virtual void register_wall_bc_fields(
    stk::mesh::Part& part,
    const WallBoundaryConditionOptions& bc) = 0;

  // Open boundaries; nothing by default.
  virtual void register_open_bc_fields(
    stk::mesh::Part& part,
    const OpenBoundaryConditionOptions& bc);

  // Inflows; nothing by default.
  virtual void register_inflow_bc_fields(
    stk::mesh::Part& part,
    const InflowBoundaryConditionOptions& bc);

  // Symmetry planes; nothing by default.
  virtual void register_symmetry_bc_fields(
    stk::mesh::Part& part,
    const SymmetryBoundaryConditionOptions& bc);

  // The linear system on the local ids' nodes, and its driver.
  virtual void initialize_linear_system();

  virtual void register_interior_algorithm(stk::mesh::Part* part) = 0;

  virtual void register_wall_bc(
    stk::mesh::Part* part,
    const WallBoundaryConditionOptions& bc) = 0;

  // Open boundaries; nothing by default.
  virtual void register_open_bc(
    stk::mesh::Part* part,
    const OpenBoundaryConditionOptions& bc);

  // Inflows; nothing by default.
  virtual void register_inflow_bc(
    stk::mesh::Part* part,
    const InflowBoundaryConditionOptions& bc);

  // Symmetry planes; nothing by default.
  virtual void register_symmetry_bc(
    stk::mesh::Part* part,
    const SymmetryBoundaryConditionOptions& bc);

  // Every boundary data at the start time, once.
  virtual void populate_boundary_data(const double time);

  // Matrix graph from the algorithms, then the linear solver (with the node
  // coordinates for MueLu).
  virtual void initialize_connectivity();

  // Quantities of the initial state, before the initial output; nothing by
  // default.
  virtual void initial_work() {}

  // What the linear solver does with its preconditioner from solve to solve,
  // and when that is valid, to the log.
  void report_preconditioner_update(std::ostream& log) const;

  // Work before a time step's solve at the new time: a new first residual and
  // the time-dependent boundary data. A derived system that overrides it calls
  // the base.
  virtual void pre_timestep_work(const double time);

  // The system's nonlinear iterations for this time step: assemble the
  // residual, solve for the increment, solution += increment; stops when the
  // residual at the updated solution is below the tolerance.
  virtual void solve_and_update();

  // Assemble the residual at the current solution and, unless converged, solve
  // for the increment and update. Returns false when converged.
  bool assemble_and_solve();

  // The time step the system asks for; no limit by default.
  virtual double compute_adaptive_time_step()
  {
    return std::numeric_limits<double>::max();
  }

  // The residual norm at the first solve of the last step.
  virtual double provide_norm() const { return firstResidualNorm_; }

  const std::string& name() const { return options_.name; }

  // Wall time (s) of solve_and_update, timed by the caller (it may be
  // overridden), accumulated over the run.
  void add_time_solve_and_update(const double seconds)
  {
    timeSolveAndUpdate_ += seconds;
  }

  // Min, average and max over the ranks of each timer, to the log; collective.
  virtual void dump_timers(std::ostream& log) const;

protected:

  Realm& realm_;

  const EquationSystemOptions options_;

  std::string dofName_;

  stk::mesh::Field<double>* solution_ = nullptr;

  stk::mesh::Field<double>* increment_ = nullptr;

  stk::mesh::Field<int>* localIds_ = nullptr;

  // Rows per node of the linear system: the solution's components.
  int numDof_ = 1;

  std::unique_ptr<LinearSystem> linsys_;

  std::unique_ptr<LinearSolver> linsolver_;

  std::unique_ptr<SolverAlgDriver> driver_;

  bool firstTimeStepSolve_ = true;

  double firstResidualNorm_ = 0.0;

  double timeSolveAndUpdate_ = 0.0;

  double timeAssemble_ = 0.0;

  double timeSolve_ = 0.0;

  // Wall time (s) of work around the solve, e.g. nodal gradients.
  double timeMisc_ = 0.0;

  // Boundary fields set at the start and, if time dependent, before every
  // step; registered in register_wall_bc.
  std::vector<std::unique_ptr<BoundaryData>> boundaryData_;

  void add_boundary_data(std::unique_ptr<BoundaryData> data);

  // The solution and increment fields of the dof, numDof components each;
  // declares <dofName>_local_ids (row and column local ids) on the parts.
  void register_solution(
    const std::string& dofName,
    stk::mesh::Field<double>& solution,
    stk::mesh::Field<double>& increment,
    const stk::mesh::PartVector& parts,
    const int numDof = 1);
};

} // namespace mare

#endif
