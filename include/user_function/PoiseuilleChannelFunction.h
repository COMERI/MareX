/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef POISEUILLE_CHANNEL_FUNCTION_H
#define POISEUILLE_CHANNEL_FUNCTION_H

#include <Kokkos_Core.hpp>

// Fully developed (Poiseuille) flow "poiseuille_channel" along z between walls
// at y = -1/2 and y = 1/2, with a mean velocity of 1:
//   u_z = 3/2 (1 - 4 y^2),  u_x = u_y = 0

namespace mare{

struct PoiseuilleChannelVelocity
{
  static constexpr int numComponents = 3;
  static constexpr bool timeDependent = false;

  KOKKOS_INLINE_FUNCTION
  static void evaluate(const double x[3], const double time, double values[numComponents])
  {
    (void)time;
    values[0] = 0.0;
    values[1] = 0.0;
    values[2] = 1.5 * (1.0 - 4.0 * x[1] * x[1]);
  }
};

} // namespace mare

#endif
