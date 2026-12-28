/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef POISEUILLE_PIPE_FUNCTION_H
#define POISEUILLE_PIPE_FUNCTION_H

#include <Kokkos_Core.hpp>

// Fully developed (Poiseuille) flow "poiseuille_pipe" along z in a pipe of radius
// R driven by the axial force G (= -dp/dz) with viscosity mu:
//   u_z = G/(4 mu) (R^2 - x^2 - y^2),  u_x = u_y = 0,  p = G (L - z)
// G = 200, mu = 1e-3 and R = 0.01 give u_z = 5 on the axis; the length L = 0.2
// gives p = 40 at z = 0 and 0 at z = L.

namespace mare{

// Exact velocity.
struct PoiseuillePipeVelocity
{
  static constexpr double G = 200.0;
  static constexpr double mu = 1.0e-3;
  static constexpr double R = 0.01;
  static constexpr int numComponents = 3;
  static constexpr bool timeDependent = false;

  KOKKOS_INLINE_FUNCTION
  static void evaluate(const double x[3], const double time, double values[numComponents])
  {
    (void)time;
    values[0] = 0.0;
    values[1] = 0.0;
    values[2] = 0.25 * G / mu * (R * R - x[0] * x[0] - x[1] * x[1]);
  }
};

// Exact pressure.
struct PoiseuillePipePressure
{
  static constexpr double G = PoiseuillePipeVelocity::G;
  static constexpr double L = 0.2;
  static constexpr int numComponents = 1;
  static constexpr bool timeDependent = false;

  KOKKOS_INLINE_FUNCTION
  static void evaluate(const double x[3], const double time, double values[numComponents])
  {
    (void)time;
    values[0] = G * (L - x[2]);
  }
};

} // namespace mare

#endif
