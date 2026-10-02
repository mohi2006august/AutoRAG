# Configuration

TideDB reads its configuration from the tide.toml file. Every setting can also be overridden with an environment variable that starts with TIDE_.

## Common settings

The storage.path setting controls where segment files are written. The storage.memtable_mb setting sets the memtable limit and defaults to 64. The replication.factor setting sets the number of replicas per shard and defaults to 3. The query.timeout setting defaults to 30 seconds.

## Ingest settings

The ingest.max_batch_points setting limits a single write request to 10,000 points by default. The ingest.max_body_mb setting rejects request bodies larger than 25 MB.

## Reloading

Most settings take effect after a restart. Retention policies and API tokens can be changed at runtime without a restart.
