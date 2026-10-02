# Security

## Authentication

TideDB authenticates clients with API tokens. An API token is a random 32-byte secret that identifies one user or service. API tokens expire after 90 days unless an administrator sets a different lifetime.

## Authorization

Authorization is role based. The reader role can run queries. The writer role can write points and run queries. The admin role can also manage users, tokens and retention policies.

## Encryption

All traffic between nodes is encrypted with mutual TLS. Client connections to the HTTP API use TLS 1.3 by default. Segment files can be encrypted at rest with AES-256-GCM when encryption at rest is enabled.

## Auditing

The audit log records every token creation, role change and failed login. Audit log entries are kept for 400 days.
