#!/bin/sh
#------------------------------------------------------------------------
#  Copyright 2026 COMERI.
#  This software is released under the license detailed
#  in the file, LICENSE, which is located in the top-level MareX
#  directory structure
#------------------------------------------------------------------------

# Runs MareX on a series of meshes, each refining the previous one by 2,
# and reports the order of convergence of the solution norms (Loo, L1, L2).
# For each mesh the template input gets its mesh, and the run's input, log,
# norm file and output take the test's name: <name> for one mesh, <name>_<k>
# (k = 1, 2, ... from the coarsest) for several. The last line of the norm
# file gives the error norms. The test fails if a
# norm differs from the gold file by more than the relative tolerance, or if
# an order on the finest pair is below the minimum. The run's norms are kept
# in <name>.norms and the orders in <name>.order: copy <name>.norms over the
# gold file to accept a new result.
#
# usage: convergence.sh <mpiexec> <np flag> <np> <mare> <template> <name>
#                       <gold> <tol> <min order> <mesh> <mesh> [<mesh> ...]

mpiexec=$1
npFlag=$2
np=$3
mare=$4
template=$5
name=$6
gold=$7
tol=$8
minOrder=$9
shift 9

: > "$name.norms"
k=0
for mesh in "$@"; do
  k=$((k + 1))
  if [ $# -eq 1 ]; then
    run=$name
  else
    run=${name}_$k
  fi
  sed -e "s|^\( *mesh:\).*|\1 mesh/$mesh.exo|" \
      -e "s|^\( *file_name:\).*|\1 $run.dat|" \
      -e "s|^\( *output_data_base_name:\).*|\1 $run.e|" \
      "$template" > "$run.i"
  "$mpiexec" "$npFlag" "$np" "$mare" -i "$run.i" -o "$run.log"
  status=$?
  if [ $status -ne 0 ]; then
    echo "FAIL: mare exited with status $status on $mesh"
    exit 1
  fi
  # mesh, node count, Loo, L1, L2
  tail -n 1 "$run.dat" | awk -v m="$mesh" '{print m, $4, $5, $6, $7}' >> "$name.norms"
done

awk -v tol="$tol" -v minOrder="$minOrder" -v orderFile="$name.order" '
  function abs(x) { return x < 0 ? -x : x }
  NR == FNR { for (c = 3; c <= 5; ++c) gold[FNR, c] = $c; numGold = FNR; next }
  { mesh[FNR] = $1; nodes[FNR] = $2; for (c = 3; c <= 5; ++c) norm[FNR, c] = $c; numRun = FNR }
  END {
    if (numRun != numGold) {
      printf "FAIL: %d meshes run, %d in the gold file\n", numRun, numGold
      exit 1
    }
    status = 0
    maxDiff = 0.0
    for (k = 1; k <= numRun; ++k) {
      for (c = 3; c <= 5; ++c) {
        diff = abs(norm[k, c] - gold[k, c]) / abs(gold[k, c])
        if (diff > maxDiff) maxDiff = diff
        if (diff > tol) {
          printf "FAIL: %s column %d norm %.12e, gold %.12e, relative diff %.3e > %s\n", mesh[k], c, norm[k, c], gold[k, c], diff, tol
          status = 1
        }
      }
    }
    printf "%-24s %10s %14s %8s %14s %8s %14s %8s\n", "mesh", "nodes", "Loo", "order", "L1", "order", "L2", "order" > orderFile
    for (k = 1; k <= numRun; ++k) {
      line = sprintf("%-24s %10d", mesh[k], nodes[k])
      for (c = 3; c <= 5; ++c) {
        if (k == 1) {
          line = line sprintf(" %14.6e %8s", norm[k, c], "-")
        } else {
          order = log(norm[k - 1, c] / norm[k, c]) / log(2.0)
          line = line sprintf(" %14.6e %8.3f", norm[k, c], order)
          if (k == numRun && order < minOrder) {
            printf "FAIL: %s column %d order %.3f < %s\n", mesh[k], c, order, minOrder
            status = 1
          }
        }
      }
      print line > orderFile
    }
    close(orderFile)
    while ((getline l < orderFile) > 0) print l
    if (status == 0) {
      printf "PASS: %d meshes, max relative diff %.3e (tolerance %s), finest orders >= %s\n", numRun, maxDiff, tol, minOrder
    }
    exit status
  }' "$gold" "$name.norms"
