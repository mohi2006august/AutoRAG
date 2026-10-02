# Query Language

TQL is the query language used by TideDB. TQL is a SQL-like language with extensions for time windows and gap filling.

## Basic queries

A TQL query selects fields from a measurement, filters by tags and time, and groups results into windows. The WINDOW clause groups points into fixed-size time buckets. The FILL clause controls how empty buckets are reported.

## Functions

TQL supports aggregation functions such as mean, max, min, sum, count and percentile. The rate function computes the per-second rate of change of a counter. The holt_winters function forecasts future values from seasonal data.

## Limits

A single query can scan at most 50 million points. Queries that exceed this limit fail with the error "scan budget exceeded". The query timeout defaults to 30 seconds.

## Continuous queries

A continuous query is a TQL query that the query engine runs on a schedule and writes back into a new measurement. Continuous queries are commonly used for downsampling.
