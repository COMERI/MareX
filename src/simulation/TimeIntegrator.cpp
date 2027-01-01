/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "simulation/TimeIntegrator.h"

#include "env/MareXEnv.h"
#include "simulation/Realm.h"

#include <algorithm>
#include <iomanip>
#include <limits>

namespace mare{

TimeIntegrator::TimeIntegrator(
  const TimeIntegratorOptions& options)
  : options_(options)
{
  timeState_.timeStep = options_.timeStep;
}

void
TimeIntegrator::run()
{
  std::ostream& log = MareXEnv::self().marexOutputP0();

  double time = options_.startTime;
  const int firstStep = options_.startStepCount + 1;
  const int lastStep = options_.startStepCount + options_.numSteps;

  bool steady = false;

  for (int step = firstStep; step <= lastStep && !steady; ++step) {

    // The Courant number of the current velocity sets the time step.
    if (options_.adaptive) {
      double timeStep = std::numeric_limits<double>::max();
      for (Realm* realm : realms_) {
        timeStep = std::min(timeStep, realm->compute_adaptive_time_step());
      }
      timeState_.timeStep = timeStep;
    }

    time += timeState_.timeStep;

    log << "step " << step << ", time " << std::scientific
        << std::setprecision(6) << time << ", time step "
        << timeState_.timeStep << std::endl;

    for (Realm* realm : realms_) {
      realm->pre_timestep_work(time);
    }

    double meanNorm = 0.0;
    for (Realm* realm : realms_) {
      realm->advance();
      meanNorm += realm->provide_mean_norm();
    }
    meanNorm /= realms_.empty() ? 1.0 : realms_.size();

    // Compared against a gold file by the regression tests.
    log << "Mean System Norm: " << std::setprecision(16) << meanNorm << " "
        << step << " " << time << std::endl;

    steady = meanNorm < options_.steadyStateNonlinearResidual;
    if (steady) {
      log << "steady state reached at step " << step << std::endl;
    }

    for (Realm* realm : realms_) {
      realm->post_process(step, time);
      realm->output(step, time, steady);
      realm->update_states();
    }
  }
}

} // namespace mare
