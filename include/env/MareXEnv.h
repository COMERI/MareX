/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef MAREX_ENV_H
#define MAREX_ENV_H

#include <stk_util/parallel/Parallel.hpp>

#include <fstream>
#include <ostream>
#include <streambuf>
#include <string>

// Process-wide environment: the communicator and the log. The log is
// std::cout itself: initialize() points it at the log file on rank 0 and at no
// buffer elsewhere, so MareX's output and that of the libraries writing to
// std::cout (Belos, STK) go to the file on rank 0 and are dropped on the
// other ranks. marexOutputP0() returns std::cout. std::cerr is untouched.

namespace mare{

class MareXEnv
{
public:

  static MareXEnv& self();

  // Restores std::cout's own buffer before the log file closes.
  ~MareXEnv();

  // Call once, after MPI is initialized; redirects std::cout to the log.
  void initialize(stk::ParallelMachine comm, const std::string& logFileName);

  std::ostream& marexOutputP0();

  stk::ParallelMachine parallel_comm() const { return comm_; }

  int parallel_rank() const { return rank_; }

  int parallel_size() const { return size_; }

  MareXEnv(const MareXEnv&) = delete;
  MareXEnv& operator=(const MareXEnv&) = delete;

private:

  MareXEnv() = default;

  stk::ParallelMachine comm_ = MPI_COMM_WORLD;
  int rank_ = 0;
  int size_ = 1;

  // The log file, rank 0 only.
  std::filebuf logBuffer_;

  // std::cout's own buffer, restored at exit.
  std::streambuf* stdoutBuffer_ = nullptr;
};

} // namespace mare

#endif
