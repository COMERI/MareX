/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef TIME_STATE_H
#define TIME_STATE_H

namespace mare{

// The time step being advanced. Owned and updated by the time integrator;
// algorithms keep a reference and read it at execute().
struct TimeState
{
  double timeStep = 0.0;
};

} // namespace mare

#endif
