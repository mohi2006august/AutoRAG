# Storage Engine

The storage engine is the component that persists points to local disk and serves them back to the query engine.

## Write-ahead log

The write-ahead log is an append-only file that records every write before it reaches the memtable. On restart, the storage engine replays the write-ahead log to rebuild any memtable contents that were not flushed. Log files are rotated when they reach 256 MB.

## Memtable

The memtable is an in-memory sorted buffer of recent points. Each shard keeps its own memtable. The default memtable limit is 64 MB per shard.

## Segments

A segment is an immutable, columnar file that holds flushed points for one shard and one time range. Segments use Gorilla compression for floating-point fields and delta-of-delta encoding for timestamps. A typical segment compresses metrics data to about 1.4 bytes per point.

## Compaction

Compaction merges small segments into larger ones and drops deleted points. Level-0 compaction starts when a shard has more than eight small segments. Compaction runs on a background thread pool with four threads by default.
