/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef BOUNDARY_DATA_H
#define BOUNDARY_DATA_H

// Interface for boundary data: execute(time) sets a boundary field on its
// part; time_dependent() says whether it is set again before every step.

namespace mare{

class BoundaryData
{
public:

  virtual ~BoundaryData() = default;

  virtual void execute(const double time) = 0;

  virtual bool time_dependent() const = 0;
};

} // namespace mare

#endif
