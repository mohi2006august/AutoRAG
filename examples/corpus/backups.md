# Backups and Restore

## Snapshots

A snapshot is a consistent, point-in-time copy of every shard's segments and metadata. Snapshots are taken every 6 hours by default. Snapshots are incremental, so each snapshot only uploads segments that changed since the previous one.

## Storage

Snapshots are stored in an S3-compatible bucket configured by the backup.bucket setting. TideDB keeps the 28 most recent snapshots and deletes older ones automatically.

## Restore

Restoring a cluster replaces all shards with the contents of a chosen snapshot. A restore of a 1 TB cluster typically takes about 40 minutes. Points written after the snapshot was taken are lost unless the write-ahead log is also restored.

## Verification

The tidectl backup verify command checks every segment checksum in a snapshot without restoring it.
