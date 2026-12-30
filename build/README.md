# Design Documents

Design documents are provided in LaTeX form and are located in [design_documents](../design_documents/).

# Building MareX

MareX needs MPI, a C++20 compiler, BLAS/LAPACK, Trilinos (STK, Kokkos, Tpetra, Belos, Ifpack2, Zoltan2, SEACAS) with its I/O libraries, and yaml-cpp. The steps below build every library from source into one install tree, in dependency order.

## Tested versions

| Package | Version | Notes |
|---|---|---|
| CMake | 3.31.10 | built from source; used for yaml-cpp, Trilinos and MareX |
| C++ compiler | Apple clang 21.0.0; GCC 14.3.0 | macOS; Ubuntu Linux |
| Open MPI | 5.0.8; 4.1.2 | macOS (Homebrew: `mpicc`, `mpicxx`, `mpif90`); Ubuntu Linux |
| BLAS/LAPACK | Homebrew `lapack`; system reference BLAS/LAPACK | macOS; Ubuntu Linux (`/usr/lib/x86_64-linux-gnu/libblas.so.3`, `liblapack.so.3`) |
| zlib | 1.3.1 | |
| HDF5 | 1.13.0 | parallel |
| Parallel-NetCDF | 1.13.0 | |
| NetCDF-C | 4.9.3 | with HDF5 and PnetCDF |
| yaml-cpp | 0.9.0 | tag `yaml-cpp-0.9.0` |
| Trilinos | develop (18.1.0-dev) | testing started at commit `d9f16d308d4`, 2026-12-18; earlier versions are not supported |

Platforms: macOS on Apple silicon with Apple clang 21.0.0, and Ubuntu Linux with GCC 14.3.0 (the whole stack built with each). Trilinos requires C++20.

## Layout

Two directories, set in every shell used below:

```sh
export build_dir=/path/to/packages     # sources and build trees
export install_dir=/path/to/install    # one prefix per package and version
```

Each package installs into `$install_dir/<package>/<version>`, so versions can sit side by side.

## 1. CMake 3.31.10

```sh
cd $build_dir
curl -LO https://github.com/Kitware/CMake/releases/download/v3.31.10/cmake-3.31.10.tar.gz
tar -zxf cmake-3.31.10.tar.gz
cd cmake-3.31.10
./bootstrap --prefix=$install_dir/cmake/3.31.10
make -j 8
make install
export cmake_exe=$install_dir/cmake/3.31.10/bin/cmake
```

## 2. zlib 1.3.1

```sh
cd $build_dir
curl -LO https://zlib.net/fossils/zlib-1.3.1.tar.gz
tar -zxf zlib-1.3.1.tar.gz
cd zlib-1.3.1
CC=mpicc CFLAGS=-O3 ./configure --prefix=$install_dir/zlib/1.3.1
make
make install
```

## 3. HDF5 1.13.0 (parallel)

```sh
cd $build_dir
curl -LO https://support.hdfgroup.org/ftp/HDF5/releases/hdf5-1.13/hdf5-1.13.0/src/hdf5-1.13.0.tar.gz
tar -zxf hdf5-1.13.0.tar.gz
cd hdf5-1.13.0
./configure CC=mpicc FC=mpif90 CXX=mpicxx \
  CFLAGS="-fPIC -O3" CXXFLAGS="-fPIC -O3" FCFLAGS="-fPIC -O3" \
  --enable-parallel --with-zlib=$install_dir/zlib/1.3.1 \
  --prefix=$install_dir/hdf5/1.13.0
make -j 8
make install
```

## 4. Parallel-NetCDF 1.13.0

NetCDF and Parallel-NetCDF must be consistent for the parallel I/O paths.

```sh
cd $build_dir
curl -LO https://parallel-netcdf.github.io/Release/pnetcdf-1.13.0.tar.gz
tar -zxf pnetcdf-1.13.0.tar.gz
cd pnetcdf-1.13.0
./configure --prefix=$install_dir/pnetcdf/1.13.0 \
  CC=mpicc FC=mpif90 CXX=mpicxx CFLAGS="-O3" --disable-fortran
make -j 8
make install
```

## 5. NetCDF-C 4.9.3

```sh
cd $build_dir
curl -L -o netcdf-c-4.9.3.tar.gz https://codeload.github.com/Unidata/netcdf-c/tar.gz/v4.9.3
tar -zxf netcdf-c-4.9.3.tar.gz
cd netcdf-c-4.9.3
h5=$install_dir/hdf5/1.13.0
pn=$install_dir/pnetcdf/1.13.0
zl=$install_dir/zlib/1.3.1
./configure --prefix=$install_dir/netcdf/4.9.3 \
  CC=mpicc FC=mpif90 CXX=mpicxx \
  CFLAGS="-I$h5/include -I$pn/include -O3" CPPFLAGS="-I$h5/include -I$pn/include" \
  LDFLAGS="-L$h5/lib -L$pn/lib -L$zl/lib -Wl,-rpath,$h5/lib" \
  --enable-pnetcdf --enable-parallel-tests --enable-netcdf-4 \
  --disable-shared --disable-fsync --disable-dap --disable-doxygen --disable-v2
make -j 8
make install
```

## 6. yaml-cpp 0.9.0

MareX needs 0.9.0; the 0.6.2 headers fail MareX's `-Werror` build.

```sh
cd $build_dir
git clone https://github.com/jbeder/yaml-cpp.git
cd yaml-cpp
git checkout yaml-cpp-0.9.0
mkdir build_0.9.0
cd build_0.9.0
$cmake_exe -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc \
  -DCMAKE_BUILD_TYPE=Release -DYAML_BUILD_SHARED_LIBS=OFF \
  -DCMAKE_INSTALL_PREFIX=$install_dir/yaml/0.9.0 ..
make -j 8
make install
```

## 7. Trilinos (develop)

```sh
cd $build_dir
git clone https://github.com/trilinos/Trilinos.git
cd Trilinos
git checkout develop        # testing started at d9f16d308d4
mkdir build
cd build
```

Put the script below in the build directory as `do-configTrilinos_release`, replace the `/path/to/...` entries at its top, then:

```sh
./do-configTrilinos_release
make -j 16
make install
```

`do-configTrilinos_release` (on macOS with Homebrew, for example, `mpi_base_dir=/opt/homebrew` and the libraries are `/opt/homebrew/opt/lapack/lib/liblapack.3.dylib` and `libblas.3.dylib`):

```sh
# Edit these paths for your machine.
mpi_base_dir=/path/to/mpi                # contains bin/mpicxx and include/mpi.h
install_dir=/path/to/install             # the install_dir of the Layout section
cmake_exe=$install_dir/cmake/3.31.10/bin/cmake

netcdf_install_dir=$install_dir/netcdf/4.9.3
hdf_install_dir=$install_dir/hdf5/1.13.0
pnetcdf_install_dir=$install_dir/pnetcdf/1.13.0

lapack_install_lib=/path/to/liblapack.so  # .dylib on macOS
blas_install_lib=/path/to/libblas.so      # .dylib on macOS

trilinos_install_dir=$install_dir/Trilinos_nightly_release

EXTRA_ARGS=$@

# Remove the old cache; files produced by make are kept.
find . -name "CMakeFiles" -exec rm -rf {} \;
rm -f CMakeCache.txt

$cmake_exe \
-DCMAKE_INSTALL_PREFIX=$trilinos_install_dir \
-DCMAKE_CXX_STANDARD:STRING=20 \
-DCMAKE_BUILD_TYPE=RELEASE \
-DTrilinos_ENABLE_EXPLICIT_INSTANTIATION:BOOL=ON \
-DTpetra_INST_DOUBLE:BOOL=ON \
-DTpetra_INST_INT_LONG:BOOL=ON \
-DTpetra_INST_INT_LONG_LONG:BOOL=OFF \
-DTpetra_INST_COMPLEX_DOUBLE=OFF \
-DTrilinos_ENABLE_TESTS:BOOL=OFF \
-DTrilinos_ENABLE_ALL_OPTIONAL_PACKAGES=OFF \
-DTrilinos_ALLOW_NO_PACKAGES:BOOL=OFF \
-DTPL_ENABLE_MPI=ON \
-DMPI_BASE_DIR:PATH=$mpi_base_dir \
-DTPL_ENABLE_SuperLU=OFF \
-DTPL_ENABLE_Boost:BOOL=OFF \
-DTrilinos_ENABLE_Epetra:BOOL=OFF \
-DTrilinos_ENABLE_Tpetra:BOOL=ON \
-DTrilinos_ENABLE_ML:BOOL=OFF \
-DTrilinos_ENABLE_MueLu:BOOL=ON \
-DTrilinos_ENABLE_Stratimikos:BOOL=OFF \
-DTrilinos_ENABLE_Thyra:BOOL=OFF \
-DTrilinos_ENABLE_EpetraExt:BOOL=OFF \
-DTrilinos_ENABLE_AztecOO:BOOL=OFF \
-DTrilinos_ENABLE_Belos:BOOL=ON \
-DTrilinos_ENABLE_Ifpack2:BOOL=ON \
-DTrilinos_ENABLE_Amesos2:BOOL=ON \
-DTrilinos_ENABLE_Zoltan2:BOOL=ON \
-DTrilinos_ENABLE_Ifpack:BOOL=OFF \
-DTrilinos_ENABLE_Amesos:BOOL=OFF \
-DTrilinos_ENABLE_Zoltan:BOOL=ON \
-DTrilinos_ENABLE_STKMesh:BOOL=ON \
-DTrilinos_ENABLE_STKSimd:BOOL=ON \
-DTrilinos_ENABLE_STKIO:BOOL=ON \
-DTrilinos_ENABLE_STKTransfer:BOOL=ON \
-DTrilinos_ENABLE_STKSearch:BOOL=ON \
-DTrilinos_ENABLE_STKUtil:BOOL=ON \
-DTrilinos_ENABLE_STKTopology:BOOL=ON \
-DTrilinos_ENABLE_STKBalance:BOOL=OFF \
-DTrilinos_ENABLE_STKUnit_tests:BOOL=OFF \
-DTrilinos_ENABLE_STKUnit_test_utils:BOOL=OFF \
-DTrilinos_ENABLE_gtest:BOOL=OFF \
-DTrilinos_ENABLE_SEACASExodus:BOOL=ON \
-DTrilinos_ENABLE_SEACASEpu:BOOL=ON \
-DTrilinos_ENABLE_SEACASExodiff:BOOL=ON \
-DTrilinos_ENABLE_SEACASNemspread:BOOL=ON \
-DTrilinos_ENABLE_SEACASNemslice:BOOL=ON \
-DTrilinos_ENABLE_SEACASIoss:BOOL=ON \
-DKokkos_ENABLE_ATOMICS_BYPASS=ON \
-DKokkos_ENABLE_DEPRECATED_CODE_4=OFF \
-DTPL_ENABLE_Netcdf:BOOL=ON \
-DNetCDF_ROOT:PATH=${netcdf_install_dir} \
-DHDF5_ROOT:PATH=${hdf_install_dir} \
-DHDF5_NO_SYSTEM_PATHS=ON \
-DPNetCDF_ROOT:PATH=${pnetcdf_install_dir} \
-DTPL_BLAS_LIBRARIES=${blas_install_lib} \
-DTPL_LAPACK_LIBRARIES=${lapack_install_lib} \
$EXTRA_ARGS \
..
```

This builds Kokkos with the Serial backend only. `Kokkos_ENABLE_ATOMICS_BYPASS` is valid only for Serial; a GPU build needs the CUDA or HIP backend instead.

## 8. MareX

`build/do-configMare_nightly_release` configures MareX against the Trilinos and yaml-cpp installs; edit `install_dir` at its top. Run it from a build directory next to `build/`:

```sh
cd MareX
mkdir build_release
cd build_release
../build/do-configMare_nightly_release
make -j 8
```

MareX builds optimized by default: with no `CMAKE_BUILD_TYPE`, its CMake sets `Release` (`-O3 -DNDEBUG`), and the script also passes it. Arguments given to the script are passed on to CMake after its own options, so they override them.

### Debug and checking options

For development, build in a separate directory with more checking:

```sh
mkdir build_debug
cd build_debug
../build/do-configMare_nightly_release -DCMAKE_BUILD_TYPE=Debug
```

Without `NDEBUG` this turns on:

- MareX's own debug checks, for example in `sum_into` (a column missing from the graph, or a node count that does not match the element);
- STK's field checks (`STK_FIELD_BOUNDS_CHECK`): type, layout, memory space and bounds of every `data<>()` and `entity_values` access.

A debug build runs many times slower; use it to find errors, not for timings. Other compiler checks can be added the same way, for example `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined"`.

### Mesh generator

The test meshes are in `mesh/`. To build the generator that wrote the unit-cube meshes, `tools/mesh/gen_cube.cpp`, configure with `-DMARE_BUILD_MESH_TOOLS=ON` (the script passes `OFF`):

```sh
../build/do-configMare_nightly_release -DMARE_BUILD_MESH_TOOLS=ON
make gen_cube
./gen_cube 32 tet10 cube_tet10_32_perturbed.exo 0.2 1 8
```

It runs serial and writes `block_1` and `surface_1` to `surface_6` (x = 0, x = 1, y = 0, y = 1, z = 0, z = 1) on [0,1]^3, with N^3 hexahedra split into six tetrahedra each. Optional arguments perturb a base mesh with B^3 hexahedra (amplitude, seed (default 1), B (default N), B dividing N): each base vertex moves by up to amplitude / B, keeping boundary vertices on their faces, and the N mesh is the uniform refinement of that base mesh, so meshes with the same base are nested. The meshes in `mesh/cube_*_perturbed.exo` use amplitude 0.2, seed 1, B = 8, with N = 8, 16, 32.

## 9. Testing

```sh
cd build_release
$install_dir/cmake/3.31.10/bin/ctest
```

The unit tests (`cvfem_*`), the regression tests (`cvfemHC_np1|2`, `cvfemHCLumped_np1|2`) and the convergence tests (`cvfemHCMMSConvTet4_np4`, `cvfemHCMMSConvTet10_np4`, on perturbed cubes) should all pass. `tests/integrated/cvfemHCMMSConvergence/plot_convergence.gp` (gnuplot, optional) plots the convergence tests' norms against the total number of nodes. Each regression test runs in `tests/integrated/<name>/np<N>` and compares the per-step residual norms with `tests/integrated/<name>/<name>.norm.gold`.

### Nightly testing

1. **Test.** Each machine runs its own copy of [buildMareX.sh](buildMareX.sh), which pulls main and runs [dashboard.cmake](../dashboard.cmake) with CTest. That configures MareX with the machine's own configure script, builds it, runs the tests and submits the results to CDash.
2. **Report.** The [MareX CDash dashboard](https://my.cdash.org/projects/2280) holds the results: the git revision, configure output, build errors and warnings, and every test.
3. **Summarize.** Once a day, at 15:00 UTC (8:00 MST), the workflow [cdash.yml](../.github/workflows/cdash.yml) reads the latest result of each machine from CDash, draws one badge per machine and publishes the badges on GitHub Pages. The top [README](../README.md) shows them. It builds nothing and makes no commits.

| Badge | Meaning |
|---|---|
| Green | share of the tests that passed |
| Red | share that failed; all red if configure or build failed |
| Yellow | share that did not run |
| Grey | no report in the last two days |

To add a machine:

1. On the [CDash profile page](https://my.cdash.org/profile), create a submit-only token for the MareX project. Save it on the machine in `~/.cdash_token` and run `chmod 600 ~/.cdash_token`. Never put it in the repository.
2. Copy `buildMareX.sh` to the nightly directory, next to a clone of MareX, and set the module and machine settings at its top. The configure script is a copy of `do-configMare_nightly_release` with the machine's paths.
3. Try it without submitting: `mareXSubmit=OFF ./buildMareX.sh`. The full output is in `MareXDashboard.txt` and the test results are in `MareXRtest.txt`. To test a branch, add `mareXBranch=<branch>`.
4. Schedule it every night, after the Trilinos build, so that MareX starts before 15:00 UTC, when a new CDash day begins.
5. Add the site name to `sites` in `cdash.yml`, and a badge line to the top README.

## GPU build (NVIDIA CUDA)

MareX has not yet been built or run on a GPU, so treat this section as a starting point, not a tested recipe. The libraries in steps 1 to 6 are host libraries and do not change; Trilinos and MareX are rebuilt with Kokkos' CUDA backend.

### Environment

The CUDA toolkit (`nvcc`) must be on the `PATH`. Kokkos compiles CUDA through `nvcc_wrapper`, which Trilinos ships in `packages/kokkos/bin`; point the MPI wrapper at it so `mpicxx` compiles with `nvcc`:

```sh
export NVCC_WRAPPER_DEFAULT_COMPILER=g++          # host compiler nvcc uses
export OMPI_CXX=$build_dir/Trilinos/packages/kokkos/bin/nvcc_wrapper   # Open MPI
# export MPICH_CXX=...                            # MPICH equivalent
```

### Changes to `do-configTrilinos_release`

Remove:

```sh
-DKokkos_ENABLE_ATOMICS_BYPASS=ON \
```

It turns off atomics, which is valid only when everything runs serially; on a GPU, threads assemble into shared rows with atomics.

Add (pick the one architecture flag for your GPU):

```sh
-DCMAKE_CXX_COMPILER=mpicxx \
-DTPL_ENABLE_CUDA:BOOL=ON \
-DKokkos_ENABLE_CUDA:BOOL=ON \
-DKokkos_ENABLE_SERIAL:BOOL=ON \
-DKokkos_ENABLE_CUDA_LAMBDA:BOOL=ON \
-DKokkos_ARCH_AMPERE80:BOOL=ON \
-DTpetra_ASSUME_GPU_AWARE_MPI:BOOL=OFF \
```

| GPU | Architecture flag |
|---|---|
| V100 | `Kokkos_ARCH_VOLTA70` |
| A100 | `Kokkos_ARCH_AMPERE80` |
| RTX 30xx, A10, A40 | `Kokkos_ARCH_AMPERE86` |
| L40, RTX 40xx | `Kokkos_ARCH_ADA89` |
| H100 | `Kokkos_ARCH_HOPPER90` |

- `Kokkos_ENABLE_SERIAL` keeps a host execution space next to CUDA, for the host-side set-up (mesh reading, graph construction).
- `Tpetra_ASSUME_GPU_AWARE_MPI`: set it `ON` only if the MPI build is CUDA-aware, so Tpetra sends device buffers directly; otherwise it stages through the host.
- Unified memory is not needed: MareX keeps its data on the device and synchronizes explicitly. Tpetra allocates in device memory by default; its option `Tpetra_ALLOCATE_IN_SHARED_SPACE` (default `OFF` at the tested commit) moves allocations to unified memory and should stay off.
- Install into a separate prefix, e.g. `trilinos_install_dir=$install_dir/Trilinos_cuda_release`, so the Serial and CUDA builds sit side by side.

### MareX

MareX's CMake does not take its compiler from Trilinos, so name the wrapper when configuring, and point the configure script at the CUDA Trilinos install:

```sh
mkdir build_cuda
cd build_cuda
../build/do-configMare_nightly_release -DCMAKE_BUILD_TYPE=RELEASE \
  -DCMAKE_CXX_COMPILER=$build_dir/Trilinos/packages/kokkos/bin/nvcc_wrapper
```

(edit `trilinos_install_dir` in the script, or copy the script, for the CUDA install). MareX builds with `-Werror`, and `nvcc` warns about things the host compiler does not; expect to fix or silence some warnings on the first CUDA build.

### What to check on the first run

- The unit tests and regression tests pass, and the regression norms match the gold files to the same tolerance as the Serial build.
- Run the tests once in a debug build (Section 8, Debug and checking options), so STK's field checks (`STK_FIELD_BOUNDS_CHECK`) and MareX's own checks run on the device. STK has no separate field-sync debugger at the tested commit; correctness of host/device copies comes from `data<>()` itself, and `modify_on_host()`/`modify_on_device()` always throw if the other side holds an uncleared modification.
- To find unintended host/device copies (a performance issue, not a correctness one), run under a Kokkos profiling tool; STK marks its field synchronizations as Kokkos profiling regions.
- Compare the fused and separate heat-conduction algorithms (`[lumped_time_diffusion]` against `[lumped_time, diffusion]`) for time and occupancy; on a GPU the fused kernel uses more registers per thread, so it is not certain to be faster.
