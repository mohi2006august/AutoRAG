# TideDB Overview

TideDB is a distributed time-series database built for metrics, events and sensor data. It stores data as points, where each point has a measurement name, a set of tags, one or more fields and a timestamp.

## Design goals

TideDB favours write throughput over complex transactions. A single node can ingest roughly 400,000 points per second on commodity hardware. The project targets operators who run between three and fifty nodes.

## Components

A TideDB cluster has four main components. The ingest service accepts writes from clients and validates them. The storage engine persists points to local disk. The query engine plans and executes TQL queries. The coordinator tracks cluster membership and assigns shards to nodes.

## Licensing

TideDB is released under the Apache 2.0 license. Enterprise support is sold separately by the maintainers.
