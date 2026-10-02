# Glossary

A measurement is a named collection of points, similar to a table in a relational database.

A tag is an indexed key-value pair attached to a point, used for filtering and grouping.

A field is an unindexed value attached to a point, such as a temperature reading.

A series is the unique combination of a measurement and a full set of tag values.

Cardinality is the number of distinct series in a database.

The coordinator is the component that tracks cluster membership and assigns shards to nodes.

The ingest service is the component that accepts writes from clients and validates them.

Gorilla compression is an encoding scheme for floating-point values that stores the XOR of consecutive values.

A quorum is a majority of the replicas of a shard.
