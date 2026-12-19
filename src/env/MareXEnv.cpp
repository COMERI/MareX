/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "env/MareXEnv.h"

#include <iostream>
#include <stdexcept>

namespace mare{

MareXEnv&
MareXEnv::self()
{
  static MareXEnv env;
  return env;
}

void
MareXEnv::initialize(
  stk::ParallelMachine comm,
  const std::string& logFileName)
{
  comm_ = comm;
  rank_ = stk::parallel_machine_rank(comm);
  size_ = stk::parallel_machine_size(comm);

  // std::cout is the log: the file on rank 0, dropped elsewhere.
  stdoutBuffer_ = std::cout.rdbuf();
  if (rank_ == 0) {
    if (logBuffer_.open(logFileName, std::ios::out) == nullptr) {
      throw std::runtime_error("MareXEnv: cannot open log file " + logFileName);
    }
    std::cout.rdbuf(&logBuffer_);
  }
  else {
    std::cout.rdbuf(nullptr);
  }
}

MareXEnv::~MareXEnv()
{
  if (stdoutBuffer_ != nullptr) {
    std::cout.rdbuf(stdoutBuffer_);
  }
}

std::ostream&
MareXEnv::marexOutputP0()
{
  return std::cout;
}

} // namespace mare
