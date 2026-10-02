# Client SDKs

Official client SDKs exist for Python, Go, Java and TypeScript.

## Batching

The Python client buffers points and sends them in batches of 5,000 points or every 1 second, whichever comes first. Larger batches improve throughput but increase memory use on the client.

## Retries

The client SDKs retry failed writes with exponential backoff. The default retry policy makes up to 5 attempts and caps the delay at 30 seconds. Writes rejected with a validation error are never retried.

## Line protocol

The line protocol is the plain-text format clients use to send points over HTTP. Each line contains a measurement, tags, fields and an optional nanosecond timestamp. Points without a timestamp receive the server time on arrival.
