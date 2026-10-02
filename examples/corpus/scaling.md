# Scaling

## Adding nodes

When a node joins the cluster, the coordinator gradually moves shards onto it. This process is called rebalancing. Rebalancing moves at most two shards per node at a time to limit network load.

## Removing nodes

Before a node is removed, operators run tidectl drain and wait until the node holds no leader replicas. The coordinator then re-creates the node's replicas on other nodes.

## Hot shards

A hot shard is a shard that receives far more writes than its peers. TideDB splits a hot shard when its write rate stays above 50,000 points per second for 15 minutes. Splitting creates two shards that each cover half of the original tag space.

## Capacity planning

As a rule of thumb, each node needs 1 GB of memory per 100,000 active series.
