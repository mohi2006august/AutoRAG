# Retention and Downsampling

## Retention policies

A retention policy defines how long TideDB keeps raw points. The default retention policy keeps raw data for 30 days. When a shard falls entirely outside its retention window, the storage engine deletes the whole shard instead of deleting individual points.

## Downsampling

Downsampling stores lower-resolution aggregates of old data. A common setup keeps raw points for 30 days, one-minute averages for one year, and one-hour averages forever. Downsampling is implemented with continuous queries.

## Tiered storage

Tiered storage moves segments older than a configurable age to object storage. Segments in object storage remain queryable, but reads from them are slower. Tiered storage requires an S3-compatible bucket.
