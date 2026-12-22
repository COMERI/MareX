#------------------------------------------------------------------------
#  Copyright 2026 COMERI.
#  This software is released under the license detailed
#  in the file, LICENSE, which is located in the top-level MareX
#  directory structure
#------------------------------------------------------------------------

# Plots the nodal Loo, L1 and L2 error norms of one or more mesh series against the
# total number of nodes on one log-log plot. In 3D the node count grows like h^-3,
# so the h^2, h^3 and h^4 reference lines have slopes -2/3, -1 and -4/3; h^2 starts
# at twice the coarsest Loo error of the first series, h^3 at twice the coarsest Loo
# error of the last series and h^4 at half its coarsest L1 error.
# Each .norms file has one line per mesh: mesh, nodes, Loo, L1, L2 (written by
# tests/integrated/convergence.sh in each test's build directory). Not part of the tests.
#
# usage (from build/tests/integrated/cvfemHCMMSConvergence, after ctest):
#   gnuplot <source>/tests/integrated/cvfemHCMMSConvergence/plot_convergence.gp
#   gnuplot -e "files='a.norms b.norms'; titles='Tet4 Tet10'; out='c.pdf'; label='title'" plot_convergence.gp

if (!exists("files")) files = 'cvfemHCMMSConvTet4_np4/cvfemHCMMSConvTet4.norms cvfemHCMMSConvTet10_np4/cvfemHCMMSConvTet10.norms'
if (!exists("titles")) titles = 'Tet4 Tet10'
if (!exists("out")) out = 'convergence.pdf'
if (!exists("label")) label = 'steady\_3d\_thermal'

numSeries = words(files)
do for [i = 1:numSeries] {
    f = word(files, i)
    if (system(sprintf("test -r '%s' && echo 1 || echo 0", f)) eq "0") {
        exit error sprintf("cannot read %s", f)
    }
}
first = word(files, 1)
last = word(files, numSeries)

# reference lines
stats first using 2:3 nooutput
nFirst = STATS_min_x; eFirst = STATS_max_y; nFirstMax = STATS_max_x
stats last using 2:3 nooutput
nLast = STATS_min_x; eLastLoo = STATS_max_y; nMax = STATS_max_x
stats last using 2:4 nooutput
eLastL1 = STATS_max_y
span(x, a, b) = (x >= a * 0.999 && x <= b * 1.001) ? 1.0 : NaN
ref2(x) = span(x, nFirst, nFirstMax) * 2.0 * eFirst * (x / nFirst)**(-2.0 / 3.0)
ref3(x) = span(x, nLast, nMax) * 2.0 * eLastLoo * (x / nLast)**(-1.0)
ref4(x) = span(x, nLast, nMax) * 0.5 * eLastL1 * (x / nLast)**(-4.0 / 3.0)

set terminal pdfcairo enhanced color size 8in,5.5in font "Times,16"
set output out

colors = "#1f77b4 #d62728 #2ca02c #9467bd"

set title label . ": nodal error norms"
set xlabel "total number of nodes"
set ylabel "error"
set logscale xy
set format x "10^{%L}"
set format y "10^{%L}"
set key outside right center
set grid
set samples 2000

# reference slopes: thick, distinct dashes and colors, spanning their series' nodes, labeled at their right ends
set label 1 "h^2" at nFirstMax * 1.15, ref2(nFirstMax) tc rgb "black" font "Times,16"
set label 2 "h^3" at nMax * 1.15, ref3(nMax) tc rgb "#ff7f0e" font "Times,16"
set label 3 "h^4" at nMax * 1.15, ref4(nMax) tc rgb "#8c564b" font "Times,16"

plot for [i = 1:numSeries] word(files, i) using 2:3 with linespoints lw 2 pt 7 lc rgb word(colors, i) title word(titles, i) . " L{/Symbol \245}", \
     for [i = 1:numSeries] word(files, i) using 2:4 with linespoints lw 2 pt 5 lc rgb word(colors, i) dt 2 title word(titles, i) . " L1", \
     for [i = 1:numSeries] word(files, i) using 2:5 with linespoints lw 2 pt 9 lc rgb word(colors, i) dt 4 title word(titles, i) . " L2", \
     ref2(x) with lines lw 3 lc rgb "black" dt (12, 6) title "h^2", \
     ref3(x) with lines lw 3 lc rgb "#ff7f0e" dt (12, 5, 2, 5) title "h^3", \
     ref4(x) with lines lw 3 lc rgb "#8c564b" dt (3, 4) title "h^4"
