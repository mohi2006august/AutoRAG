# Replication

## Shards and replicas

A shard is a slice of the data covering one measurement group and one time window. By default each shard covers 24 hours of data. Each shard keeps three replicas spread across availability zones.

## Leaders

Every shard has exactly one leader replica. The leader replica accepts writes for its shard and forwards them to the follower replicas. Followers apply writes in the same order as the leader.

## Write quorum

A write is acknowledged once a quorum of replicas has stored it in the write-ahead log. With the default replication factor of three, the quorum is two replicas.

## Leader election

When a leader becomes unavailable, the coordinator promotes the follower with the most recent log position. Leader election usually completes in under 3 seconds. During an election, writes to the affected shard are buffered by the ingest service for up to 10 seconds.

## Catching up

A replica that falls behind is rebuilt from the latest snapshot and then replays the missing log entries from the leader.
