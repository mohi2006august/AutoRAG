# Architecture

## Write path

The ingest service writes every incoming point to the write-ahead log before acknowledging the client. After the log write succeeds, the point is added to the memtable. When the memtable reaches 64 MB, the storage engine flushes it to an immutable segment file.

## Read path

The query engine reads from the memtable and from segment files at the same time. Recent points are usually served from the memtable, while older points come from segments. The query engine merges both sources before applying aggregation functions.

## Coordination

The coordinator stores cluster metadata in an embedded Raft group. Every node sends a heartbeat to the coordinator every 2 seconds. A node that misses five consecutive heartbeats is marked unavailable.

## Networking

Nodes communicate over gRPC on port 7480. Clients connect to the HTTP API on port 8086.
