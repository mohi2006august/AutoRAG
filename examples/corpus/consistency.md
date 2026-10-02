# Consistency Levels

TideDB lets each query choose a consistency level.

## Levels

The one level reads from any single replica and returns the fastest answer. The quorum level reads from a majority of replicas and returns the newest value they agree on. The leader level reads only from the leader replica and always sees acknowledged writes.

## Defaults

The default consistency level for queries is quorum. Dashboards that tolerate slightly stale data often switch to the one level to reduce latency.

## Staleness

A follower replica may lag behind the leader by up to 500 milliseconds under normal load. Reads at the one level can therefore miss points written in the last half second.
