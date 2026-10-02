# Operations

## Monitoring

Every node exposes Prometheus metrics on port 9273. The most important health metric is tide_ingest_lag_seconds, which measures how far the memtable is behind the write-ahead log.

## Alerts

The recommended alert fires when ingest lag stays above 5 seconds for 10 minutes. A second alert fires when free disk space drops below 15 percent.

## Command-line tool

The tidectl tool is the command-line interface for operating a cluster. The tidectl status command prints the health of every node and shard. The tidectl drain command moves all shard leaders off a node before maintenance.

## Upgrades

TideDB supports rolling upgrades between adjacent minor versions. Operators should drain each node before upgrading it.
