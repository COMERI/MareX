#!/bin/bash

#
# Usage: cd /path/to/nightly/testing
#        ./buildMareX.sh
#

#
# Requirements: Needs: /home/someone/.cdash_token
#

# assign base directory
moduleDirectory=/path/to/module

# make sure our paths are set
source $moduleDirectory/name_of_module

# machine settings
nightlyDirectory=/path/to/MareX        # contains the MareX clone
configFile=/path/to/config/file        # this machine's configure script
ctestExe=/path/to/bin/ctest            # path to ctest
siteName=ThreadRipper                  # keep the same every night
buildName=Ubuntu-gcc-14.3.0            # keep the same every night
numJobs=8

# run settings; override on the command line
mareXBranch=${mareXBranch:-main}
mareXSubmit=${mareXSubmit:-ON}

# pull
cd "$nightlyDirectory/MareX" || exit 1
git fetch origin
git checkout "$mareXBranch"
git pull origin "$mareXBranch"

# configure, build, test and submit; full output in MareXDashboard.txt
rm -rf build_nightly_release
"$ctestExe" -S dashboard.cmake -V \
  -DBUILD_DIR="$PWD/build_nightly_release" \
  -DSITE="$siteName" \
  -DBUILD_NAME="$buildName" \
  -DCONFIG_FILE="$configFile" \
  -DJOBS="$numJobs" \
  -DSUBMIT="$mareXSubmit" > "$nightlyDirectory/MareXDashboard.txt" 2>&1

# test results in MareXRtest.txt
grep -E "Test +#|tests passed|result:" "$nightlyDirectory/MareXDashboard.txt" > "$nightlyDirectory/MareXRtest.txt"
