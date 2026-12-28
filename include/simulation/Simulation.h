/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef SIMULATION_H
#define SIMULATION_H

#include "input/InputOptions.h"

#include <stk_util/parallel/Parallel.hpp>

#include <memory>
#include <vector>

// The top of a run: the realms and the time integrator, built from the
// parsed input. initialize() sets up every realm; run() steps in time.

namespace mare{

class Realm;
class TimeIntegrator;

class Simulation
{
public:

  Simulation(stk::ParallelMachine comm, const SimulationOptions& options);

  ~Simulation();

  void initialize();

  void run();

private:

  const SimulationOptions options_;

  // Owns the time state the realms refer to, so it is declared before them.
  std::unique_ptr<TimeIntegrator> timeIntegrator_;

  std::vector<std::unique_ptr<Realm>> realms_;
};

} // namespace mare

#endif
