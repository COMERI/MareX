/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef ALGORITHM_TYPE_H
#define ALGORITHM_TYPE_H

namespace mare{

// WALL: specified-value walls (weak temperature or velocity); WALL_HF:
// heat-flux walls (convection, adiabatic); OPEN: open boundaries; INFLOW:
// specified-velocity inflows; SYMMETRY: symmetry planes. Separate types give
// separate algorithms of one class, e.g. the weak velocity at walls and
// inflows, which read different fields.
enum AlgorithmType{
  INTERIOR  = 0,
  WALL      = 1,
  WALL_HF   = 2,
  OPEN      = 3,
  INFLOW    = 4,
  SYMMETRY  = 5
};

} // namespace mare

#endif
