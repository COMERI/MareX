/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#ifndef LINEAR_SYSTEM_H
#define LINEAR_SYSTEM_H

#include <Kokkos_Core.hpp>

#include <Teuchos_Comm.hpp>
#include <Teuchos_RCP.hpp>

#include <Tpetra_FECrsGraph.hpp>
#include <Tpetra_FECrsMatrix.hpp>
#include <Tpetra_FEMultiVector.hpp>
#include <Tpetra_Import.hpp>
#include <Tpetra_Map.hpp>
#include <Tpetra_MultiVector.hpp>

#include <stk_mesh/base/BulkData.hpp>
#include <stk_mesh/base/Entity.hpp>
#include <stk_mesh/base/Field.hpp>
#include <stk_mesh/base/NgpTypes.hpp>
#include <stk_mesh/base/Types.hpp>
#include <stk_mesh/base/Selector.hpp>

#include <set>
#include <unordered_map>
#include <vector>

// A matrix and right-hand side assembled from device kernels, numDof rows per
// mesh node (node-major: the dofs of a node are consecutive rows, global id
// numDof (node id - 1) + dof + 1). Rows are the locally owned nodes followed
// by the shared nodes that another processor owns. Tpetra holds the storage,
// and the mapping from a mesh node to its rows is kept here, so algorithms
// only deal with nodes.
//
// Call order: register_nodes(), the graph builders or add_connection() for
// every matrix entry (the algorithms do this in initialize_connectivity()),
// finalize(), then for each
// assembly zero(), sum_into() from device kernels through device_handle(), and
// load_complete(). A LinearSolver solves after load_complete().
//
// The node-to-row mapping lives in a two-component integer nodal field: the
// row local id and the column local id of the node's first dof on this
// processor; the other dofs follow.
//
// Construction (register_nodes() through finalize()) runs on the host, once
// per connectivity; Tpetra's FECrsGraph is filled only from the host. Every
// assembly and solve afterwards runs on the device.

namespace mare{

class LinearSystem
{
public:

  // Tpetra's default ordinals and Kokkos node.
  using Scalar = double;
  using LO = Tpetra::Map<>::local_ordinal_type;
  using GO = Tpetra::Map<>::global_ordinal_type;
  using Node = Tpetra::Map<>::node_type;

  // FE classes: assembled in the owned+shared state, solved in the owned state.
  using MapType = Tpetra::Map<LO, GO, Node>;
  using ImportType = Tpetra::Import<LO, GO, Node>;
  using GraphType = Tpetra::FECrsGraph<LO, GO, Node>;
  using MatrixType = Tpetra::FECrsMatrix<Scalar, LO, GO, Node>;
  using VectorType = Tpetra::FEMultiVector<Scalar, LO, GO, Node>;
  using MultiVector = Tpetra::MultiVector<Scalar, LO, GO, Node>;

  // Device-side matrix (KokkosSparse) and right-hand side view.
  using LocalMatrix = typename MatrixType::local_matrix_device_type;
  using RhsView = typename VectorType::dual_view_type::t_dev;

  LinearSystem(
    stk::mesh::BulkData& bulk,
    stk::mesh::Field<int>& localIds,
    const Teuchos::RCP<const Teuchos::Comm<int>>& comm,
    const int numDof = 1);

  // Host: choose the nodes that get rows. Owned nodes get the first rows, in
  // order of global id, and shared nodes owned elsewhere follow.
  void register_nodes(const stk::mesh::Selector& rowSelector);

  // Host: declare that the matrix has an entry at (row node, column node).
  // Repeated declarations are removed.
  void add_connection(
    stk::mesh::Entity rowNode,
    stk::mesh::Entity columnNode);

  // Host: every node of each locally owned element of the parts connects to
  // every node of that element.
  void build_elem_to_node_graph(const stk::mesh::PartVector& parts);

  // Host: every node of each locally owned face of the parts connects to every
  // node of that face.
  void build_face_to_node_graph(const stk::mesh::PartVector& parts);

  // Host: for each locally owned face of the parts, every node of the face's
  // element connects to every node of that element.
  void build_face_elem_to_node_graph(const stk::mesh::PartVector& parts);

  // Host: build the maps, graph, matrix and vectors. No connections can be
  // added afterwards.
  void finalize();

  // Open the owned+shared state and zero values; the graph is fixed.
  void zero();

  // Close the assembly: shared rows are added (ADD export) into their owners'
  // rows, and the matrix and right-hand side switch to the owned state.
  void load_complete();

  // Device: copy a nodal field into x (on owned_node_map(), one column per
  // field component) for the owned nodes.
  void copy_stk_to_tpetra(
    const stk::mesh::Field<double>& field,
    MultiVector& x);

  // Device: copy x (on owned_map(), one column) into a numDof-component nodal
  // field on every node with rows; shared nodes get their owner's values.
  void copy_tpetra_to_stk(
    const MultiVector& x,
    stk::mesh::Field<double>& field);

  int num_dof() const { return numDof_; }

  // Accessors, valid after finalize(). The node map has one entry per owned
  // node (node ids); it is the owned map when numDof is 1.
  const Teuchos::RCP<const MapType>& owned_map() const { return ownedMap_; }

  const Teuchos::RCP<const MapType>& owned_node_map() const { return ownedNodeMap_; }

  const Teuchos::RCP<MatrixType>& matrix() const { return matrix_; }

  const Teuchos::RCP<VectorType>& rhs() const { return rhs_; }

  // What a device kernel needs to add into the system; copy it into the kernel.
  // Valid between zero() and load_complete().
  template <typename IdData>
  struct DeviceHandle
  {
    LocalMatrix matrix;  // owned+shared rows
    RhsView rhs;         // owned+shared rows, one column
    IdData ids;          // row and column local id of each node's first dof

    // lhs is the row-major block for the numNodes given nodes with numDof dofs
    // each, row (node i, dof a) = i numDof + a; rhsValues its right-hand side.
    // Entries may be added from many threads at once.
    template <int numNodes, int numDof = 1, typename Nodes>
    KOKKOS_FUNCTION
    void sum_into(
      const Nodes& nodes,
      const double* lhs,
      const double* rhsValues) const
    {
#ifndef NDEBUG
      if (static_cast<int>(nodes.size()) != numNodes) {
        Kokkos::abort("LinearSystem::sum_into: wrong number of nodes");
      }
#endif

      constexpr int numRows = numNodes * numDof;

      LO rowLid[numRows];
      LO colLid[numRows];

      // Node to row and column local ids; a node's dofs are consecutive.
      for (int i = 0; i < numNodes; ++i) {
        auto id = ids.entity_values(nodes[i]);
        for (int a = 0; a < numDof; ++a) {
          rowLid[i * numDof + a] = id(stk::mesh::ComponentIdx(0)) + a;
          colLid[i * numDof + a] = id(stk::mesh::ComponentIdx(1)) + a;
        }
      }

      // Row r of the block; returns the number of columns found.
      for (int r = 0; r < numRows; ++r) {

        const LO numUpdated =
          matrix.sumIntoValues(
            rowLid[r],
            colLid,
            numRows,
            &lhs[r * numRows],
            false,   // columns not sorted
            true);   // atomic

#ifndef NDEBUG
        // Every column must already be in the row's graph.
        if (numUpdated != numRows) {
          Kokkos::abort("LinearSystem::sum_into: column not in graph");
        }
#else
        (void)numUpdated;
#endif

        Kokkos::atomic_add(&rhs(rowLid[r], 0), rhsValues[r]);
      }
    }

    // Right-hand side only, for terms without a matrix; rhsValues as in
    // sum_into.
    template <int numNodes, int numDof = 1, typename Nodes>
    KOKKOS_FUNCTION
    void sum_into_rhs(
      const Nodes& nodes,
      const double* rhsValues) const
    {
#ifndef NDEBUG
      if (static_cast<int>(nodes.size()) != numNodes) {
        Kokkos::abort("LinearSystem::sum_into_rhs: wrong number of nodes");
      }
#endif

      for (int i = 0; i < numNodes; ++i) {
        const LO rowLid =
          ids.entity_values(nodes[i])(stk::mesh::ComponentIdx(0));
        for (int a = 0; a < numDof; ++a) {
          Kokkos::atomic_add(&rhs(rowLid + a, 0), rhsValues[i * numDof + a]);
        }
      }
    }
  };

  // Device views of the system and the local-id field; marks the right-hand
  // side modified on the device.
  auto device_handle()
  {
    auto idData =
      localIds_.data<
        stk::mesh::ReadOnly,
        stk::ngp::DeviceSpace>();

    return DeviceHandle<decltype(idData)>{
      matrix_->getLocalMatrixDevice(),
      rhs_->getLocalViewDevice(Tpetra::Access::ReadWrite),
      idData};
  }

private:

  // Every node of the list connects to every node of the list.
  void connect_all(const stk::mesh::Entity* nodes, const unsigned numNodes);

  stk::mesh::BulkData& bulk_;

  // Row (component 0) and column (component 1) local id of each row node's
  // first dof.
  stk::mesh::Field<int>& localIds_;

  Teuchos::RCP<const Teuchos::Comm<int>> comm_;

  // Rows per node.
  const int numDof_;

  // Selector of the nodes that get rows, from register_nodes().
  stk::mesh::Selector rowSelector_;

  // Registered nodes: owned first, then shared, each in order of global id.
  // Node index n holds rows [n numDof, (n + 1) numDof).
  std::vector<stk::mesh::Entity> nodes_;
  std::vector<GO> globalIds_;                  // node id of each node index
  std::unordered_map<GO, LO> rowOfGlobalId_;  // node id to node index
  std::size_t numOwned_ = 0;                  // nodes [0, numOwned_) are owned

  // Column node ids of each node; host only, used by finalize().
  std::vector<std::set<GO>> connections_;

  bool finalized_ = false;

  // The owned map is the leading part of the owned+shared map.
  Teuchos::RCP<const MapType> ownedMap_;
  Teuchos::RCP<const MapType> ownedPlusSharedMap_;
  Teuchos::RCP<const MapType> ownedNodeMap_;
  Teuchos::RCP<const ImportType> importer_;  // owned -> owned+shared
  Teuchos::RCP<GraphType> graph_;
  Teuchos::RCP<MatrixType> matrix_;
  Teuchos::RCP<VectorType> rhs_;
};

} // namespace mare

#endif
