# Troubleshooting

## Write errors

The error "partial write: field type conflict" means a field was written with a different type than earlier points in the same shard. TideDB rejects the conflicting points and accepts the rest of the batch.

The error "shard unavailable" means no leader replica could accept the write. It usually appears during a leader election and clears within a few seconds.

## Slow queries

Slow queries are most often caused by high-cardinality tags. A high-cardinality tag is a tag with a very large number of distinct values, such as a request id. Operators should store such values as fields instead of tags.

## Disk usage

If disk usage grows faster than expected, check whether compaction is falling behind. The metric tide_compaction_backlog reports the number of segments waiting to be compacted.
