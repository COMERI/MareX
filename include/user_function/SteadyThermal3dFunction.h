/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef STEADY_THERMAL_3D_FUNCTION_H
#define STEADY_THERMAL_3D_FUNCTION_H

#include <Kokkos_Core.hpp>

// Manufactured steady heat conduction solution "steady_3d_thermal" with
// k = 1 and a = 1:
//   T = k/4 (cos(2 a pi x) + cos(2 a pi y) + cos(2 a pi z))
//   S = -div(k grad T) = k/4 (2 a pi)^2 (cos(2 a pi x) + cos(2 a pi y) + cos(2 a pi z))
// One struct per field and per source term, each with the user-function
// interface: numComponents, timeDependent and evaluate(x, time, values).

namespace mare{

struct SteadyThermal3dConstants
{
  static constexpr double a = 1.0;
  static constexpr double k = 1.0;
  static constexpr double pi = 3.14159265358979323846;
};

// Exact temperature.
struct SteadyThermal3dTemperature : SteadyThermal3dConstants
{
  static constexpr int numComponents = 1;
  static constexpr bool timeDependent = false;

  KOKKOS_INLINE_FUNCTION
  static void evaluate(const double x[3], const double time, double values[numComponents])
  {
    (void)time;
    const double c = 2.0 * a * pi;
    values[0] = 0.25 * k * (Kokkos::cos(c * x[0]) + Kokkos::cos(c * x[1]) + Kokkos::cos(c * x[2]));
  }
};

// Source of the heat conduction equation.
struct SteadyThermal3dSource : SteadyThermal3dConstants
{
  static constexpr int numComponents = 1;
  static constexpr bool timeDependent = false;

  KOKKOS_INLINE_FUNCTION
  static void evaluate(const double x[3], const double time, double values[numComponents])
  {
    (void)time;
    const double c = 2.0 * a * pi;
    values[0] = 0.25 * k * c * c
      * (Kokkos::cos(c * x[0]) + Kokkos::cos(c * x[1]) + Kokkos::cos(c * x[2]));
  }
};

} // namespace mare

#endif
