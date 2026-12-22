/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

// Unit cube [0,1]^3: N^3 hexahedra split into 6 tetrahedra each (Kuhn), TET_4 or TET_10 (straight edges).
// Parts: block_1 and surface_1..6 at x = 0, x = 1, y = 0, y = 1, z = 0, z = 1 (sideblocks surface_tri3_k or surface_tri6_k).
// Optional perturbation of a base mesh with B^3 hexahedra (B divides N; default B = N): each base vertex
// coordinate moves by up to amplitude / B (uniform, fixed seed), except along a boundary normal, so face
// vertices stay on their faces and corners stay fixed. The N mesh is the uniform refinement of the perturbed
// base mesh: its vertices are placed by the piecewise-linear map of the base tetrahedra (the Kuhn split is
// self-similar), so meshes with the same base, amplitude and seed are nested and keep the base element shapes.
// usage: gen_cube <N> <tet4|tet10> <file.exo> [<amplitude> [<seed> [<B>]]]   (serial)

#include <stk_io/StkMeshIoBroker.hpp>
#include <stk_io/IossBridge.hpp>
#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/MeshBuilder.hpp>
#include <stk_mesh/base/MetaData.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/CoordinateSystems.hpp>
#include <stk_mesh/base/FEMHelpers.hpp>
#include <stk_util/parallel/Parallel.hpp>
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>
#include <iostream>

int main(int argc, char** argv)
{
  if (argc < 4 || argc > 7 || (std::string(argv[2]) != "tet4" && std::string(argv[2]) != "tet10")) {
    std::cerr << "usage: gen_cube <N> <tet4|tet10> <file.exo> [<amplitude> [<seed> [<B>]]]" << std::endl;
    return 1;
  }
  stk::ParallelMachine comm = stk::parallel_machine_init(&argc, &argv);
  Kokkos::initialize(argc, argv);
  {
    const int N = std::stoi(argv[1]);
    const bool quad = std::string(argv[2]) == "tet10";
    const std::string file = argv[3];
    const double amplitude = argc > 4 ? std::stod(argv[4]) : 0.0;
    const unsigned seed = argc > 5 ? static_cast<unsigned>(std::stoul(argv[5])) : 1u;
    const int B = argc > 6 ? std::stoi(argv[6]) : N;
    if (B <= 0 || N % B != 0) {
      throw std::runtime_error("gen_cube: the base B must divide N");
    }

    std::shared_ptr<stk::mesh::BulkData> bulkPtr = stk::mesh::MeshBuilder(comm).set_spatial_dimension(3).create();
    stk::mesh::BulkData& bulk = *bulkPtr;
    stk::mesh::MetaData& meta = bulk.mesh_meta_data();
    stk::mesh::Part& block = meta.declare_part_with_topology("block_1", quad ? stk::topology::TET_10 : stk::topology::TET_4);
    stk::io::put_io_part_attribute(block);
    std::vector<stk::mesh::Part*> surf(6);
    for (int s = 0; s < 6; ++s) {
      surf[s] = &meta.declare_part("surface_" + std::to_string(s + 1), meta.side_rank());
      stk::io::put_io_part_attribute(*surf[s]);
      stk::mesh::Part& sub = meta.declare_part_with_topology("surface_" + std::string(quad ? "tri6_" : "tri3_") + std::to_string(s + 1), quad ? stk::topology::TRI_6 : stk::topology::TRI_3);
      stk::io::put_io_part_attribute(sub);
      meta.declare_part_subset(*surf[s], sub);
    }
    auto& coords = meta.declare_field<double>(stk::topology::NODE_RANK, "coordinates");
    stk::mesh::put_field_on_mesh(coords, meta.universal_part(), 3, nullptr);
    stk::io::set_field_output_type(coords, stk::io::FieldOutputType::VECTOR_3D);
    meta.set_coordinate_field(&coords);
    meta.commit();

    const double h = 1.0 / N;
    auto vid = [&](int i, int j, int k) { return (stk::mesh::EntityId)(1 + i + (N + 1) * (j + (N + 1) * k)); };
    const stk::mesh::EntityId nv = (N + 1) * (N + 1) * (N + 1);
    std::map<std::pair<stk::mesh::EntityId, stk::mesh::EntityId>, stk::mesh::EntityId> edgeId;
    std::map<stk::mesh::EntityId, std::array<double, 3>> xyz;
    for (int k = 0; k <= N; ++k) for (int j = 0; j <= N; ++j) for (int i = 0; i <= N; ++i) xyz[vid(i, j, k)] = {i * h, j * h, k * h};
    // orientation is taken from the unperturbed vertices
    const auto xyz0 = xyz;
    if (amplitude > 0.0) {
      // perturbed base lattice
      auto bid = [&](int i, int j, int k) { return i + (B + 1) * (j + (B + 1) * k); };
      std::vector<std::array<double, 3>> base((B + 1) * (B + 1) * (B + 1));
      std::mt19937 rng(seed);
      std::uniform_real_distribution<double> unit(-1.0, 1.0);
      for (int k = 0; k <= B; ++k) for (int j = 0; j <= B; ++j) for (int i = 0; i <= B; ++i) {
        const int idx[3] = {i, j, k};
        for (int d = 0; d < 3; ++d) {
          const double r = unit(rng);
          base[bid(i, j, k)][d] = idx[d] / static_cast<double>(B);
          if (idx[d] > 0 && idx[d] < B) base[bid(i, j, k)][d] += amplitude / B * r;
        }
      }
      // each vertex through the piecewise-linear map of the base Kuhn tetrahedra
      const int ratio = N / B;
      for (int k = 0; k <= N; ++k) for (int j = 0; j <= N; ++j) for (int i = 0; i <= N; ++i) {
        const int idx[3] = {i, j, k};
        int cell[3];
        double u[3];
        for (int d = 0; d < 3; ++d) {
          cell[d] = std::min(idx[d] / ratio, B - 1);
          u[d] = (idx[d] - cell[d] * ratio) / static_cast<double>(ratio);
        }
        // the tetrahedron containing u: the path from cell corner 0 along the axes in decreasing u
        int order[3] = {0, 1, 2};
        std::sort(order, order + 3, [&](int a, int b) { return u[a] > u[b]; });
        const double w[4] = {1.0 - u[order[0]], u[order[0]] - u[order[1]], u[order[1]] - u[order[2]], u[order[2]]};
        int corner[3] = {cell[0], cell[1], cell[2]};
        std::array<double, 3> x = {0.0, 0.0, 0.0};
        for (int v = 0; v < 4; ++v) {
          if (v > 0) ++corner[order[v - 1]];
          for (int d = 0; d < 3; ++d) x[d] += w[v] * base[bid(corner[0], corner[1], corner[2])][d];
        }
        xyz[vid(i, j, k)] = x;
      }
    }
    auto det3 = [](const double e[3][3]) {
      return e[0][0]*(e[1][1]*e[2][2]-e[1][2]*e[2][1]) - e[0][1]*(e[1][0]*e[2][2]-e[1][2]*e[2][0]) + e[0][2]*(e[1][0]*e[2][1]-e[1][1]*e[2][0]);
    };
    double minVolumeRatio = 1.0e300;
    const int kuhn[6][4] = {{0,1,3,7},{0,1,5,7},{0,2,3,7},{0,2,6,7},{0,4,5,7},{0,4,6,7}};
    const int edge[6][2] = {{0,1},{1,2},{2,0},{0,3},{1,3},{2,3}};
    std::vector<std::vector<stk::mesh::EntityId>> elems;
    for (int k = 0; k < N; ++k) for (int j = 0; j < N; ++j) for (int i = 0; i < N; ++i) {
      stk::mesh::EntityId v[8];
      for (int c = 0; c < 8; ++c) v[c] = vid(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1));
      for (auto& t : kuhn) {
        std::vector<stk::mesh::EntityId> n = {v[t[0]], v[t[1]], v[t[2]], v[t[3]]};
        double e[3][3];
        for (int a = 0; a < 3; ++a) for (int d = 0; d < 3; ++d) e[a][d] = xyz0.at(n[a + 1])[d] - xyz0.at(n[0])[d];
        // positive orientation
        if (det3(e) < 0) std::swap(n[1], n[2]);
        // the perturbed element must stay positive
        for (int a = 0; a < 3; ++a) for (int d = 0; d < 3; ++d) e[a][d] = xyz[n[a + 1]][d] - xyz[n[0]][d];
        const double ratio = det3(e) / (h * h * h);
        if (ratio <= 0.0) throw std::runtime_error("gen_cube: perturbation inverts an element; reduce the amplitude");
        minVolumeRatio = std::min(minVolumeRatio, ratio);
        if (quad) {
          for (auto& ed : edge) {
            auto key = std::minmax(n[ed[0]], n[ed[1]]);
            auto it = edgeId.find(key);
            if (it == edgeId.end()) {
              const stk::mesh::EntityId id = nv + 1 + edgeId.size();
              it = edgeId.emplace(key, id).first;
              std::array<double, 3> m;
              for (int d = 0; d < 3; ++d) m[d] = 0.5 * (xyz[key.first][d] + xyz[key.second][d]);
              xyz[id] = m;
            }
            n.push_back(it->second);
          }
        }
        elems.push_back(n);
      }
    }
    bulk.modification_begin();
    std::vector<stk::mesh::Entity> elemEnt;
    for (size_t e = 0; e < elems.size(); ++e) {
      stk::mesh::EntityIdVector ids(elems[e].begin(), elems[e].end());
      elemEnt.push_back(stk::mesh::declare_element(bulk, block, e + 1, ids));
    }
    for (auto& [id, x] : xyz) {
      stk::mesh::Entity node = bulk.get_entity(stk::topology::NODE_RANK, id);
      double* c = stk::mesh::field_data(coords, node);
      for (int d = 0; d < 3; ++d) c[d] = x[d];
    }
    // boundary sides: element faces with all vertices on a cube face
    const stk::topology topo = quad ? stk::topology::TET_10 : stk::topology::TET_4;
    for (size_t e = 0; e < elems.size(); ++e) {
      for (unsigned f = 0; f < 4; ++f) {
        stk::mesh::EntityId fn[6];
        topo.face_nodes(elems[e].data(), f, fn);
        for (int s = 0; s < 6; ++s) {
          const int d = s / 2; const double val = (s % 2) ? 1.0 : 0.0;
          bool on = true;
          for (int a = 0; a < 3; ++a) on = on && std::fabs(xyz[fn[a]][d] - val) < 1e-12;
          if (on) {
            stk::mesh::Part& sub = *meta.get_part("surface_" + std::string(quad ? "tri6_" : "tri3_") + std::to_string(s + 1));
            bulk.declare_element_side(elemEnt[e], f, stk::mesh::PartVector{&sub});
          }
        }
      }
    }
    bulk.modification_end();
    stk::io::StkMeshIoBroker io(comm);
    io.set_bulk_data(bulkPtr);
    const size_t idx = io.create_output_mesh(file, stk::io::WRITE_RESULTS);
    io.write_output_mesh(idx);
    std::cout << file << ": " << elems.size() << " elements, " << xyz.size() << " nodes, min 6 V/h^3 "
              << minVolumeRatio << std::endl;
  }
  Kokkos::finalize();
  stk::parallel_machine_finalize();
  return 0;
}
