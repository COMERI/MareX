/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TIME_INTEGRATOR_H
#define TIME_INTEGRATOR_H

#include "input/InputOptions.h"
#include "simulation/TimeState.h"

#include <vector>

// Time loop over its realms: advance every realm, write output, then set the
// old states for the next step. The step is fixed, or adaptive: the input step
// first, then the smallest step any realm asks for. The loop ends at the last
// step, or when the mean residual is below the steady-state value.

namespace mare{

class Realm;

class TimeIntegrator
{
public:

  explicit TimeIntegrator(const TimeIntegratorOptions& options);

  // Realms are advanced in the order they are added.
  void add_realm(Realm* realm) { realms_.push_back(realm); }

  void run();

  double start_time() const { return options_.startTime; }

  const TimeState& time_state() const { return timeState_; }

private:

  const TimeIntegratorOptions options_;

  TimeState timeState_;

  std::vector<Realm*> realms_;
};

} // namespace mare

#endif
