# Deployment

This page is for running groundkit as a shared service that other people or programs
can reach, not as a command-line tool on one laptop. If that is not you, skip it.
Nothing here is required for normal use: `grk ingest`, `grk search`, `grk serve` and
`grk serve-mcp` run on a laptop with no container runtime and no credentials, which is
what SPEC.md §10 makes the definition of done.

The one fact to take from a quick skim is in the next section: **this service has no
login and no password**, so the network address it is reachable at is the only thing
between your documents and anyone who finds that address.

The deployment paths live in `infra/`: a container image, a compose stack (several
containers started together with Docker Compose), Kubernetes manifests and a Terraform
module (code that provisions one AWS server). This page is the map and the warnings.
`infra/README.md` is the operating manual, and the ADRs linked below give the reasoning.

## Read this first: there is no authentication

Every operation is read-only, which satisfies SPEC.md §7's shared-secret requirement
vacuously: the requirement applies to operations that change something, and there are
none. [ADR-0014](../adr/ADR-0014-read-only-service-surface-and-outbound-endpoint-safety.md)
decision 7 states the consequence, and it governs this page: **the address the service
is reachable at decides who can talk to it.** A `search` response carries document text
and absolute source paths; `index_status` and `list_collections` carry collection
topology.

Locally, the process enforces two controls against two different callers. `grk serve`
refuses a non-loopback `--host` unless you pass `--allow-remote-access`; that decides who
can open a connection. When the bind stays private, the service also validates the
`Host` header on both transports
([ADR-0024](../adr/ADR-0024-host-header-validation-on-both-transports.md)); that decides
which requests are answered once a connection exists. The second closes a path the bind
never did: a page on any site you visit can point its own hostname at `127.0.0.1` with a
short-TTL DNS answer, and your browser then talks to the service as same-origin and
reads every response. The packet arrives from loopback, so only the `Host` header
distinguishes it.

Neither control is authentication. Whether the second is on depends on whether the bind
is *routable*, not on how you typed it:

- `grk serve --host localhost --allow-remote-access` resolves to loopback, so
  validation stays on. The flag is required because a hostname is not an address
  literal and cannot be classified without a resolver.
- `--host 127.0.0.2` stays on, and the allow-list names that address.
- `--host 0.0.0.0 --allow-remote-access` turns it off, deliberately. Once the port is
  routable, a `Host` check stops nobody who could not already connect, and a restrictive
  list would break every reverse-proxy deployment, which is the one way to put
  authentication in front of a service that ships none.
- A hostname that does not resolve fails closed.

Each case logs which way it went.

**In a container none of that applies**, because a process bound to `127.0.0.1` inside a
container is reachable from nothing: not the host, a sibling container or a published
port. Every surface below therefore binds `0.0.0.0 --allow-remote-access`, and `Host`
validation is off there by design. The guarantee moves one layer out, and each surface
re-establishes it in its own terms
([ADR-0021](../adr/ADR-0021-container-exposure-and-filesystem-hardening.md) decision 1):

| Surface | What keeps it private | How you reach it |
|---|---|---|
| compose | host-loopback publish (`127.0.0.1:8765:8765`) | `curl http://127.0.0.1:8765/…` |
| Kubernetes | `ClusterIP` Service **and** a default-deny-ingress NetworkPolicy | `kubectl port-forward` |
| Terraform (AWS) | security group with no ingress rules at all | SSM port forwarding |

The Kubernetes row needs both objects and is the weakest. A `ClusterIP` closes the
cluster's *edge*, but any pod in any namespace can dial it, so alone it is a smaller
blast radius, not a boundary. The NetworkPolicy closes that, and it is **silently
inert** on a cluster whose CNI (the plugin that implements pod networking) does not
enforce one: the API server accepts it, reports no status and emits no warning. compose
and Terraform rest on a kernel-level socket bind instead, which depends on nothing.

The image itself cannot enforce any of this. `docker run -p 8765:8765 groundkit` and
`--network host` both publish an unauthenticated, content-bearing surface on every
interface of the host.

## The container image

Every option below runs this image. It is multi-stage (the shipped image holds only what
is needed to run), built from the repository root, runs as a fixed non-root uid
(`10001`) and has a read-only root filesystem. The uid is part of the image's public
contract: a Kubernetes `runAsUser`, a Docker named volume's inherited ownership and a
host bind mount must all name the same identity.

Three mounts, three different answers:

| Path | Mode | Why |
|---|---|---|
| `/` | read-only | Nothing the service does writes into the image. |
| `/data/corpus` | **read-only** | Citation resolution re-reads source files and never writes one. |
| `/data/index` | **read-write** | SQLite's WAL sidecar files, `CREATE TABLE IF NOT EXISTS` and the open-time chmod. |

The third row matters. [Known limitations](../limitations.md) records that "read-only
does not mean the process writes no bytes". What the read-only mount buys is the
**corpus**: the documents every citation resolves against are unwritable by the serving
process, enforced by the kernel rather than in Python. The index directory stays
writable, and no mount flag changes that while the store is in WAL mode
([ADR-0002](../adr/ADR-0002-index-persistence.md)).

The image carries the `dense` and `otel` extras and not `rerank`: torch is multiple
gigabytes, so the image cannot serve rerank requests (`grk serve --rerank` needs that
extra; [ADR-0012](../adr/ADR-0012-rerank-eval-stage-reorders-upstream-stage.md)).

## The compose stack

Four services (groundkit, Ollama, an OpenTelemetry collector and Jaeger) with no
credentials and no host port bound anywhere but loopback. Ollama and the collector
publish nothing; they are reachable only from the stack's own network.

One detail looks like a hole in the SSRF guard (the check that stops groundkit being
tricked into fetching an address it should not). The service reaches Ollama at
`http://ollama:11434`, which resolves to a private RFC1918 bridge address, not loopback.
That works because `OllamaEmbedder` sets `_allow_private_endpoint` as a **class
attribute** scoped to that one provider (ADR-0014 decision 10), not because the guard is
relaxed. An OpenAI-compatible endpoint pointed at a private address is still refused.

### Traces: instrumented and verified

groundkit emits OpenTelemetry spans (timed records of one operation) on
`Indexer.index_source`, `Indexer.index_directory`, `Retriever.search` and
`Synthesizer.synthesize`. The collector and Jaeger are wired in the compose stack.
**If the Jaeger UI is empty against a running stack, treat that as a fault to
investigate.** `infra/README.md`'s dated "Verification status" table records what was
run, and its "Traces" section walks the collector-to-Jaeger synthetic-payload check
that separates a receive problem from an export problem.

What a span may carry is an allowlist, not a denylist
([ADR-0022](../adr/ADR-0022-observability-dependency-shape-and-span-attribute-allowlist.md)
decision 3): collection, mode, counts, latency and a typed failure code. Never query
text, chunk content, citation spans, absolute source paths or metadata-filter values. A
span attribute is worse than an INFO log for the same data, because it leaves the
process by design.

## Kubernetes

One replica with `strategy: Recreate`, both forced by the storage model: the index is a
file-based store on a `ReadWriteOnce` claim (one pod can mount it for writing), so a
second pod cannot mount it and a rolling update would hang on a Multi-Attach error. Every
deploy is downtime.

The probes target two dedicated read-only routes: `GET /healthz` for startup and
liveness (static, no I/O) and `GET /readyz` for readiness (one `stat` of the index
directory, `503` if it is not a directory). ADR-0014's parity test still asserts the
registered route set is exactly the four declared operations, excluding these two `GET`
pairs and nothing else
(`docs/specs/phase-6-iac-observability.md` §4.2). They prove the process serves HTTP
and the index directory exists; they do **not** prove any collection is usable.

Two one-shot manifests sit beside the base and are deliberately not part of it: a Job's
pod template is immutable, so it would break the second `apply -k`, and a loader pod
would hold the RWO claim the Deployment needs. The ingest Job has its own kustomization
because a kustomize `images:` transformer rewrites only its own kustomization's
resources. Applied loose, the Job kept the unpublished placeholder image and ended in
`ImagePullBackOff`. **Set the image in both places.**

**Delete the ingest Job before re-applying it.** `apply` over a completed Job is
accepted but creates no pod, so a following `wait --for=condition=complete` returns
immediately against the previous run. Until `ttlSecondsAfterFinished` collects the Job,
re-ingesting after copying new documents reports success having done nothing.

**Scale the Deployment to zero before running either one-shot.** One RWO claim admits
one pod, so on a multi-node cluster the one-shot otherwise sits Pending on a
multi-attach error. On a single-node cluster the scale-down is unnecessary, which is
what makes skipping it a trap: it passes in the small case and stalls in the real one.
After scaling back up, the new pod opens the index fresh and serves the new content. A
running service also reopens on its own when it sees a newer ingest
([ADR-0013](../adr/ADR-0013-collection-runtime-persisted-staleness-marker.md)).

## Terraform (AWS)

One EC2 instance, one encrypted EBS volume (its attached disk) with its own lifecycle,
and no inbound path.
[ADR-0020](../adr/ADR-0020-terraform-target-single-host-with-block-storage.md) records
the alternatives. The decisive one is storage, not provider preference: SQLite's WAL
coordination uses a memory-mapped `-shm` sidecar that is not reliable over a network
filesystem, which rules out every serverless-container-plus-managed-filesystem option.

The rest of this section is for whoever runs `terraform apply`. Skip to
[Verification status](#verification-status) if you only need the shape of the guarantee.
Each of these five facts applies cleanly, boots, passes a probe, and then fails at a
distance from its cause:

- **The instance needs outbound HTTPS during bootstrap** (it installs docker and pulls
  the image), so a private subnet wants a NAT gateway. `create_ssm_vpc_endpoints`
  carries the Session Manager control channel only; on an egress-free subnet it yields
  an instance you can open a session to and no service running on it.
- **The dense path needs its own egress rule, and the module derives one.** Ollama
  listens on 11434 and the standing egress rule is 443, so `embedding_base_url` also
  produces a rule scoped to that endpoint. A DNS-name host on a non-443 port cannot be
  resolved to a CIDR at plan time and needs `embedding_egress_cidr`. An IPv6 endpoint is
  refused at any port, because every rule the module writes is `cidr_ipv4`. Both fail at
  `plan` with the reason, rather than as an embed call that times out on a deployment
  that applied cleanly.
- **The deployment is x86_64**, so `instance_type` is validated. The AMI filter and the
  single-architecture image both need it, and a Graviton type is refused at `plan`.
  Supporting arm64 is a multi-architecture image build.
- **A private ECR image is detected and authenticated.** When `container_image` matches
  the private-ECR host pattern (including `.amazonaws.com.cn`), the role gains
  `AmazonEC2ContainerRegistryReadOnly` and bootstrap runs `docker login`; otherwise
  neither happens. An unauthenticated pull of a private image ends bootstrap before the
  service unit is written, and the instance then looks healthy while serving nothing.
- **The service requires its data mount, not merely ordering after it.** The fstab
  entry uses `nofail` on purpose (there is no SSH ingress, so an instance stuck in
  emergency mode is unreachable), so a reboot without the EBS volume still boots.
  `RequiresMountsFor=/srv/groundkit` on the unit stops docker creating the bind-mount
  paths on the root disk and serving an empty index that looks healthy.

**The module creates no backup schedule.** `prevent_destroy` on the data volume means it
survives instance replacement and nothing more. SPEC.md §7 is explicit that a
collection's data is content, not a rebuildable index. The SQLite store, its `.lance`
vector-store sibling and its `.snapshots` directory of fetched URL content all hold
document text, and none is inferable from another's absence. A backup that copies the
SQLite file alone cannot restore what a `.snapshots`-backed citation needs to verify
against. Backup scope and retention are product decisions owed before any real
deployment.

## Verification status

SPEC.md §1.4 requires each IaC path to be verified with the date recorded. The table in
`infra/README.md` carries a dated row for every path above: the Terraform `fmt`,
`validate` and template rendering, the compose file's parse, a real `docker compose up`
with an ingested search served over the loopback publish, a Kubernetes `apply -k`
reaching Ready, and a Terraform `plan` and `apply` against a real AWS account. Several
rows carry a scope note rather than a blanket pass (the multi-node `ReadWriteOnce` path
is called out as unverified), so read the notes before treating a green row as broader
than it is. That table is the authority, and only someone who ran the thing updates it.

## Next

[MCP clients](mcp-clients.md) covers connecting an AI assistant to a server you have
stood up. Read this page's no-authentication warning first if anything but you can
reach it. [Security](../security.md) and [Known limitations](../limitations.md) cover
what else is and is not hardened.
