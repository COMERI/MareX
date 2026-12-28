/*------------------------------------------------------------------------*/
/*  Copyright 2026 COMERI.                                                */
/*  This software is released under the license detailed                  */
/*  in the file, LICENSE, which is located in the top-level MareX         */
/*  directory structure                                                   */
/*------------------------------------------------------------------------*/

#include "linear_system/LinearSystem.h"

#include <stk_mesh/base/FieldParallel.hpp>
#include <stk_mesh/base/GetEntities.hpp>
#include <stk_mesh/base/GetNgpMesh.hpp>
#include <stk_mesh/base/NgpForEachEntity.hpp>
#include <stk_mesh/base/NgpMesh.hpp>
#include <stk_mesh/base/MetaData.hpp>

#include <stk_util/parallel/CommSparse.hpp>

#include <Kokkos_DualView.hpp>

#include <algorithm>
#include <stdexcept>

namespace mare{

LinearSystem::
LinearSystem(
  stk::mesh::BulkData& bulk,
  stk::mesh::Field<int>& localIds,
  const Teuchos::RCP<const Teuchos::Comm<int>>& comm,
  const int numDof)
  : bulk_(bulk),
    localIds_(localIds),
    comm_(comm),
    numDof_(numDof)
{
  // nothing to do
}

void
LinearSystem::register_nodes(
  const stk::mesh::Selector& rowSelector)
{
  stk::mesh::MetaData& metaData = bulk_.mesh_meta_data();

  rowSelector_ = rowSelector;

  // Owned rows: locally owned nodes. Shared rows: shared nodes that another
  // processor owns. Ghosted nodes get no row.
  const stk::mesh::Selector s_owned =
    stk::mesh::Selector(metaData.locally_owned_part())
    & rowSelector;

  const stk::mesh::Selector s_sharedNotOwned =
    stk::mesh::Selector(metaData.globally_shared_part())
    & !metaData.locally_owned_part()
    & rowSelector;

  std::vector<stk::mesh::Entity> ownedNodes;
  std::vector<stk::mesh::Entity> sharedNodes;

  stk::mesh::get_selected_entities(
    s_owned,
    bulk_.buckets(stk::topology::NODE_RANK),
    ownedNodes);

  stk::mesh::get_selected_entities(
    s_sharedNotOwned,
    bulk_.buckets(stk::topology::NODE_RANK),
    sharedNodes);

  auto byGlobalId =
    [this](const stk::mesh::Entity a, const stk::mesh::Entity b) {
      return bulk_.identifier(a) < bulk_.identifier(b);
    };

  std::sort(ownedNodes.begin(), ownedNodes.end(), byGlobalId);
  std::sort(sharedNodes.begin(), sharedNodes.end(), byGlobalId);

  // Node index = position in nodes_.
  numOwned_ = ownedNodes.size();

  nodes_ = ownedNodes;
  nodes_.insert(nodes_.end(), sharedNodes.begin(), sharedNodes.end());

  globalIds_.clear();
  rowOfGlobalId_.clear();

  for (std::size_t row = 0; row < nodes_.size(); ++row) {
    const GO gid = static_cast<GO>(bulk_.identifier(nodes_[row]));
    globalIds_.push_back(gid);
    rowOfGlobalId_[gid] = static_cast<LO>(row);
  }

  // One empty column set per node.
  connections_.assign(nodes_.size(), std::set<GO>());
}

void
LinearSystem::add_connection(
  stk::mesh::Entity rowNode,
  stk::mesh::Entity columnNode)
{
  // Ghosted or unselected row nodes are an error; any column node is accepted.
  const auto it =
    rowOfGlobalId_.find(static_cast<GO>(bulk_.identifier(rowNode)));

  if (it == rowOfGlobalId_.end()) {
    throw std::runtime_error(
      "LinearSystem::add_connection: row node is not registered");
  }

  connections_[it->second].insert(
    static_cast<GO>(bulk_.identifier(columnNode)));
}

void
LinearSystem::build_elem_to_node_graph(
  const stk::mesh::PartVector& parts)
{
  const stk::mesh::Selector s_owned =
    stk::mesh::Selector(bulk_.mesh_meta_data().locally_owned_part())
    & stk::mesh::selectUnion(parts);

  for (const stk::mesh::Bucket* bucket :
         bulk_.get_buckets(stk::topology::ELEM_RANK, s_owned)) {
    for (size_t i = 0; i < bucket->size(); ++i) {
      connect_all(bucket->begin_nodes(i), bucket->num_nodes(i));
    }
  }
}

void
LinearSystem::build_face_to_node_graph(
  const stk::mesh::PartVector& parts)
{
  const stk::mesh::MetaData& metaData = bulk_.mesh_meta_data();

  const stk::mesh::Selector s_owned =
    stk::mesh::Selector(metaData.locally_owned_part())
    & stk::mesh::selectUnion(parts);

  for (const stk::mesh::Bucket* bucket :
         bulk_.get_buckets(metaData.side_rank(), s_owned)) {
    for (size_t i = 0; i < bucket->size(); ++i) {
      connect_all(bucket->begin_nodes(i), bucket->num_nodes(i));
    }
  }
}

void
LinearSystem::build_face_elem_to_node_graph(
  const stk::mesh::PartVector& parts)
{
  const stk::mesh::MetaData& metaData = bulk_.mesh_meta_data();

  const stk::mesh::Selector s_owned =
    stk::mesh::Selector(metaData.locally_owned_part())
    & stk::mesh::selectUnion(parts);

  for (const stk::mesh::Bucket* bucket :
         bulk_.get_buckets(metaData.side_rank(), s_owned)) {
    for (size_t i = 0; i < bucket->size(); ++i) {
      // A boundary face has one element.
      const stk::mesh::Entity elem = bucket->begin_elements(i)[0];
      connect_all(bulk_.begin_nodes(elem), bulk_.num_nodes(elem));
    }
  }
}

void
LinearSystem::connect_all(
  const stk::mesh::Entity* nodes,
  const unsigned numNodes)
{
  for (unsigned a = 0; a < numNodes; ++a) {
    for (unsigned b = 0; b < numNodes; ++b) {
      add_connection(nodes[a], nodes[b]);
    }
  }
}

void
LinearSystem::finalize()
{
  if (finalized_) {
    throw std::runtime_error("LinearSystem::finalize: already finalized");
  }

  // Tpetra computes the global sizes.
  const Tpetra::global_size_t invalid =
    Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid();

  // Row global ids, node-major: the dofs of a node are consecutive.
  const GO numDof = static_cast<GO>(numDof_);
  auto dofGlobalId = [numDof](const GO nodeId, const int dof) {
    return numDof * (nodeId - 1) + dof + 1;
  };

  std::vector<GO> rowGlobalIds;
  rowGlobalIds.reserve(globalIds_.size() * numDof_);
  for (const GO nodeId : globalIds_) {
    for (int d = 0; d < numDof_; ++d) {
      rowGlobalIds.push_back(dofGlobalId(nodeId, d));
    }
  }

  // Owned rows come first in the owned+shared map, in the same order as in the
  // owned map, so the owned rows of the two maps share local ids.
  ownedMap_ =
    Teuchos::rcp(new MapType(
      invalid,
      Teuchos::ArrayView<const GO>(rowGlobalIds.data(), numOwned_ * numDof_),
      0,
      comm_));

  ownedPlusSharedMap_ =
    Teuchos::rcp(new MapType(
      invalid,
      Teuchos::ArrayView<const GO>(rowGlobalIds.data(), rowGlobalIds.size()),
      0,
      comm_));

  // One entry per owned node, for nodal data such as coordinates.
  ownedNodeMap_ = ownedMap_;
  if (numDof_ > 1) {
    ownedNodeMap_ =
      Teuchos::rcp(new MapType(
        invalid,
        Teuchos::ArrayView<const GO>(globalIds_.data(), numOwned_),
        0,
        comm_));
  }

  importer_ =
    Teuchos::rcp(new ImportType(ownedMap_, ownedPlusSharedMap_));

  // Exact graph capacity per row. A shared row holds its own columns. An owned
  // row also receives, in endAssembly(), the columns of its shared copies on
  // other processors, so those copies send their column ids to the owner.
  // Sparse exchange: each rank sends only to the ranks it has data for.
  stk::CommSparse commSparse(bulk_.parallel());

  // Calls the lambda twice (size the buffers, then fill them), then sends.
  stk::pack_and_communicate(commSparse, [&]() {
    // Shared rows only; their owner is on another rank.
    for (std::size_t row = numOwned_; row < nodes_.size(); ++row) {
      stk::CommBuffer& buffer =
        commSparse.send_buffer(bulk_.parallel_owner_rank(nodes_[row]));
      // Message per row: global id, column count, column global ids.
      buffer.pack<GO>(globalIds_[row]);
      buffer.pack<std::size_t>(connections_[row].size());
      for (const GO column : connections_[row]) {
        buffer.pack<GO>(column);
      }
    }
  });

  // Columns of owned rows that only other processors add.
  std::unordered_map<LO, std::set<GO>> remoteColumns;

  // Unpack each rank's messages in the order they were packed.
  for (int proc = 0; proc < commSparse.parallel_size(); ++proc) {
    stk::CommBuffer& buffer = commSparse.recv_buffer(proc);
    while (buffer.remaining()) {
      GO globalId = 0;
      std::size_t numColumns = 0;
      buffer.unpack<GO>(globalId);
      buffer.unpack<std::size_t>(numColumns);

      // The sender's shared row is an owned row here.
      const auto it = rowOfGlobalId_.find(globalId);
      if (it == rowOfGlobalId_.end()) {
        throw std::runtime_error(
          "LinearSystem::finalize: shared row has no owned row");
      }

      // Keep only columns this row does not already have; the set removes
      // columns sent by more than one rank.
      for (std::size_t c = 0; c < numColumns; ++c) {
        GO column = 0;
        buffer.unpack<GO>(column);
        if (connections_[it->second].count(column) == 0) {
          remoteColumns[it->second].insert(column);
        }
      }
    }
  }

  // One length per owned+shared row, filled on the host.
  Kokkos::DualView<std::size_t*, GraphType::device_type>
    rowLengths("rowLengths", rowGlobalIds.size());

  auto rowLengthsHost = rowLengths.view_host();

  // Local columns plus remote columns (owned boundary nodes only); every
  // column node brings numDof columns to each dof row of the node.
  for (std::size_t node = 0; node < nodes_.size(); ++node) {
    const auto it = remoteColumns.find(static_cast<LO>(node));
    const std::size_t numColumnNodes =
      connections_[node].size()
      + (it == remoteColumns.end() ? 0 : it->second.size());
    for (int d = 0; d < numDof_; ++d) {
      rowLengthsHost(node * numDof_ + d) = numColumnNodes * numDof_;
    }
  }

  // Written on the host; copy to the device for Tpetra.
  rowLengths.modify_host();
  rowLengths.sync_device();

  // Each row allocated to its exact length.
  graph_ =
    Teuchos::rcp(new GraphType(
      ownedMap_,
      ownedPlusSharedMap_,
      rowLengths,
      importer_));

  // Shared rows are inserted locally; endAssembly() exports them to their
  // owners and fills the graph.
  graph_->beginAssembly();

  for (std::size_t node = 0; node < connections_.size(); ++node) {
    std::vector<GO> columns;
    columns.reserve(connections_[node].size() * numDof_);
    for (const GO columnNode : connections_[node]) {
      for (int d = 0; d < numDof_; ++d) {
        columns.push_back(dofGlobalId(columnNode, d));
      }
    }

    for (int d = 0; d < numDof_; ++d) {
      graph_->insertGlobalIndices(
        dofGlobalId(globalIds_[node], d),
        Teuchos::ArrayView<const GO>(columns.data(), columns.size()));
    }
  }

  graph_->endAssembly();

  // Matrix on the fixed graph; one zeroed right-hand-side column.
  matrix_ = Teuchos::rcp(new MatrixType(graph_));

  rhs_ = Teuchos::rcp(new VectorType(ownedMap_, importer_, 1, true));

  // Store each node's row and column local id of its first dof for the device
  // kernels. The column ids belong to the column map that the matrix uses
  // while it is open for assembly; a node's dofs must be consecutive there.
  matrix_->beginAssembly();

  const auto columnMap = matrix_->getColMap();

  {
    // Host write, once; synced to the device below.
    auto idData = localIds_.data<stk::mesh::ReadWrite, stk::ngp::HostSpace>();

    for (std::size_t node = 0; node < nodes_.size(); ++node) {
      const LO column =
        columnMap->getLocalElement(dofGlobalId(globalIds_[node], 0));
      for (int d = 1; d < numDof_; ++d) {
        if (columnMap->getLocalElement(dofGlobalId(globalIds_[node], d))
            != column + d) {
          throw std::runtime_error(
            "LinearSystem::finalize: dofs of a node are not consecutive columns");
        }
      }
      auto id = idData.entity_values(nodes_[node]);
      id(stk::mesh::ComponentIdx(0)) = static_cast<int>(node * numDof_);
      id(stk::mesh::ComponentIdx(1)) = static_cast<int>(column);
    }
  }

  matrix_->endAssembly();

  // Local ids are written on the host; explicit sync to the device
  // (the device data<>() in device_handle() would also copy them).
  localIds_.sync_to_device();

  finalized_ = true;
}

void
LinearSystem::zero()
{
  // Values only; the graph and local ids do not change.
  matrix_->beginAssembly();
  matrix_->setAllToScalar(0.0);

  rhs_->beginAssembly();
  rhs_->putScalar(0.0);
}

void
LinearSystem::load_complete()
{
  // ADD export of shared rows to owners; both end in the owned state.
  matrix_->endAssembly();
  rhs_->endAssembly();
}

void
LinearSystem::copy_stk_to_tpetra(
  const stk::mesh::Field<double>& field,
  MultiVector& x)
{
  stk::mesh::MetaData& metaData = bulk_.mesh_meta_data();

  // Owned nodes with a row; shared nodes owned elsewhere have no owned row.
  const stk::mesh::Selector s_owned =
    metaData.locally_owned_part()
    & rowSelector_
    & stk::mesh::selectField(field);

  stk::mesh::NgpMesh& ngpMesh =
    stk::mesh::get_updated_ngp_mesh(bulk_);

  auto idData =
    localIds_.data<
      stk::mesh::ReadOnly,
      stk::ngp::DeviceSpace>();

  auto fieldData =
    field.data<
      stk::mesh::ReadOnly,
      stk::ngp::DeviceSpace>();

  auto xView = x.getLocalViewDevice(Tpetra::Access::OverwriteAll);

  const int numComponents = static_cast<int>(x.getNumVectors());
  const int numDof = numDof_;

  // x has one row per owned node: the node index of its first dof row.
  stk::mesh::for_each_entity_run(
    ngpMesh,
    stk::topology::NODE_RANK,
    s_owned,
    KOKKOS_LAMBDA(const stk::mesh::FastMeshIndex& index) {
      const LO node =
        idData.entity_values(index)(stk::mesh::ComponentIdx(0)) / numDof;
      auto values = fieldData.entity_values(index);
      for (int c = 0; c < numComponents; ++c) {
        xView(node, c) = values(stk::mesh::ComponentIdx(c));
      }
    });
}

void
LinearSystem::copy_tpetra_to_stk(
  const MultiVector& x,
  stk::mesh::Field<double>& field)
{
  stk::mesh::MetaData& metaData = bulk_.mesh_meta_data();

  // Nodes with a row: owned and shared nodes of the row selector.
  const stk::mesh::Selector s_rows =
    (metaData.locally_owned_part() | metaData.globally_shared_part())
    & rowSelector_
    & stk::mesh::selectField(field);

  {
    stk::mesh::NgpMesh& ngpMesh =
      stk::mesh::get_updated_ngp_mesh(bulk_);

    auto idData =
      localIds_.data<
        stk::mesh::ReadOnly,
        stk::ngp::DeviceSpace>();

    auto fieldData =
      field.data<
        stk::mesh::ReadWrite,
        stk::ngp::DeviceSpace>();

    auto xView = x.getLocalViewDevice(Tpetra::Access::ReadOnly);

    // Local copies for the device lambda (no capture of this).
    const LO numOwned = static_cast<LO>(numOwned_ * numDof_);
    const int numDof = numDof_;

    // Owned nodes take their values from x; shared nodes owned elsewhere are
    // zeroed so the parallel sum below leaves them with the owner's values.
    stk::mesh::for_each_entity_run(
      ngpMesh,
      stk::topology::NODE_RANK,
      s_rows,
      KOKKOS_LAMBDA(const stk::mesh::FastMeshIndex& index) {
        const LO row =
          idData.entity_values(index)(stk::mesh::ComponentIdx(0));
        auto values = fieldData.entity_values(index);
        for (int d = 0; d < numDof; ++d) {
          values(stk::mesh::ComponentIdx(d)) =
            row < numOwned ? xView(row + d, 0) : 0.0;
        }
      });
  }

  // Sum across shared nodes on the device.
  stk::mesh::parallel_sum<stk::ngp::DeviceSpace>(bulk_, {&field});
}

} // namespace mare
