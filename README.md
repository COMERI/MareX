![MareX logo](logo/MareX-logo-black.png "Feel free to use this logo; co-designed by SRDomino")

MareX is a device-resident CVFEM prototype on STK, Kokkos and Tpetra; a path-forward for Mare-Nalu. Claude-enabled.

MareX keeps Mare-Nalu's best ideas: equation systems owning their linear systems, algorithms keyed by type and topology, and nodal boundary data. It makes them leaner and stricter: device-resident from the start, with explicit sync rules, CRTP topology dispatch from a single list, strict input parsing, and one class per variant instead of switches in kernels. That makes it much easier to reason about and verify. At present, MareX is focused on Tet4 and Tet10 support -- possibly allowing for Wedge support for a hybrid mesh construct. Likely, two-dimensional will not be supported and even standard Hex and Pyramid is a stretch.

### Referencing MareX
When disseminating technical work that includes MareX simulations, please reference the following original Nalu citation:

	Domino, S. "Sierra Low Mach Module: Nalu Theory Manual 1.0", SAND2015-3107W, Sandia National Laboratories Unclassified Unlimited Release (UUR), 2015. https://github.com/NaluCFD/NaluDoc
	
### MareX Documentation

The MareX documentation design files are found under the design_documents directory. The working theory and design document is [MareXDesign.tex](design_documents/MareXDesign.tex); build it with `pdflatex`.

### Building MareX

Build instructions, with the tested versions of every library, are in [build/README.md](build/README.md). MareX requires Trilinos (STK, Kokkos, Tpetra, Belos, Ifpack2), MPI, C++20 and yaml-cpp 0.9.0.

### Nightly Testing Status

[![CDash](logo/cDashLogo.gif)](https://my.cdash.org/projects/2280)
[![MacMini](https://raw.githubusercontent.com/COMERI/MareX/nightly-status/MacMini.svg)](https://my.cdash.org/projects/2280)
[![ThreadRipper](https://raw.githubusercontent.com/COMERI/MareX/nightly-status/ThreadRipper.svg)](https://my.cdash.org/projects/2280)

Nightly builds and tests of the main branch are reported on the [MareX CDash dashboard](https://my.cdash.org/projects/2280). Each test machine configures and builds MareX, runs the unit, regression and convergence tests, and submits the results with [dashboard.cmake](dashboard.cmake); the notes at the top of that file describe its options.

### Help and Questions
Projects that are using MareX should use the formal github issue tracking for any questions or help. Issues are addressed by the MareX user/developer community subject to availability.
