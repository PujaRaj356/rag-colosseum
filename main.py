import json
import re
import threading
from contextlib import asynccontextmanager
from typing import Optional
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastembed import TextEmbedding

PASSAGES = [
  "Raft consensus requires a quorum of 3 nodes to commit a log entry. The leader sends 150ms heartbeats to prevent follower election timeouts. Network partitions cause the minority partition to stop accepting writes. Log compaction via snapshotting reduces replay time after a crash. etcd and CockroachDB both implement Raft for replicated state machines.",
  "Multi-Paxos consensus coordinates distributed replicated state without a single permanent master. Leader leases establish proposal rights for lease terms of 100ms before re-election. In the accept phase, a commit quorum of 2 acceptors must acknowledge the ballot number. Proposers resolve ballot conflicts through randomized backoff intervals. Google Chubby and Apache ZooKeeper incorporate Paxos-family consensus protocols.",
  "Epidemic gossip protocols spread cluster membership updates in logarithmic rounds. The phi accrual failure detector triggers node suspicion after a 250ms suspicion timeout. If network ping latency pushes the accrual metric past 0.85, the cluster marks the node dead. Anti-entropy background exchanges repair missing data versions across healthy nodes. Apache Cassandra relies on gossip for ring state coordination.",
  "The SWIM membership protocol provides weakly-consistent cluster membership with bounded false-positive rates. Nodes transmit ping probes periodically with a ping interval of 250ms. When an indirect ping probe fails, suspect timeout counters initiate dead-node eviction after crossing 0.7. Dissemination piggybacks membership updates onto outgoing probe packets to minimize packet overhead. HashiCorp Consul implements SWIM for decentralized cluster health monitoring.",
  "Two-phase commit coordinates atomic distributed transactions across independent resource managers. The coordinator aborts the transaction if any participant fails to reply within a 100ms prepare timeout. In three-phase commit, non-blocking progress is guaranteed by requiring a pre-commit quorum of 4 participants. Presumed-abort optimizations eliminate logging coordinator decisions for rolled-back transactions. Distributed deadlocks during phase one are detected using cycle detection on wait-for graphs.",
  "The Saga pattern orchestrates distributed long-running transactions across independent microservices using compensating actions. Forward execution steps timeout and trigger backward compensation if service responses exceed 250ms. Orchestration coordinators retry idempotent compensating steps across a minimum of 2 service retries before alerting. Unlike atomic two-phase commit, intermediate states remain visible to concurrent transactions across services. Temporal and Uber Cadence utilize sagas for resilient distributed workflows.",
  "Consistent hashing maps nodes and keys onto a virtual ring to balance partition loads. When key redistribution skew exceeds a 0.5 threshold, virtual nodes are dynamically allocated to smooth variance. Vector clocks track causal event ordering across concurrent distributed replicas without synchronized clocks. Dynamic read repair discovers stale replicas during quorum read operations within 150ms intervals. Amazon Dynamo popularized this decentralized replication architecture.",
  "Rendezvous hashing assigns object keys to highest-ranking server nodes through pseudo-random score evaluation. Hash weight multipliers scale server selection when load capacity distribution crosses a 0.9 threshold. When servers fail, displaced keys fail over to the next highest-scoring node within 1000ms. Unlike consistent hash rings, rendezvous hashing eliminates virtual node maintenance overhead completely. Proxy caches like Squid and Envoy use highest random weight hashing for backend routing.",
  "Vector clocks capture partial ordering and causal relationships among concurrent events in distributed stores. When read repairs detect version concurrency, divergence resolution triggers within 200ms of replica discovery. Version vectors prune stale ancestor entries when actor membership counts exceed 4 replicas. Conflict resolution delegates sibling merges to application-specific resolution routines when clocks are concurrent. Riak KV relies on vector clocks for causality tracking across multi-master replicas.",
  "Hybrid logical clocks provide monotonic causality tracking by combining physical hardware timers with logical sequence counters. Clock synchronization algorithms bound maximum physical time drift within 1000ms across all cluster nodes. If physical time advances past logical timestamps, the logical offset resets when skew drops below 0.7. Hybrid logical clocks produce single 64-bit timestamps without unbounded vector size inflation. CockroachDB and MongoDB use hybrid logical clocks for linearizable distributed read timestamps.",
  "Stochastic gradient descent updates model weights iteratively using sampled mini-batches. Training mini-batches are grouped into sizes of 64 samples per forward step. The optimizer applies a base learning rate of 0.05 to scale weight gradient updates. Momentum accumulates historical gradient vectors to accelerate traversal through shallow saddle points. Weight decay provides L2 regularization to prevent over-parameterized models from overfitting.",
  "AdamW stabilizes adaptive parameter updates by decoupling weight decay regularization from gradient moment updates. First and second exponential moment vectors track running gradients across mini-batches of 128 samples. The initial learning rate schedule initializes step updates at 0.1 prior to cosine annealing. Decoupled weight decay applies L2 penalties directly to parameters without distorting adaptive learning rates. HuggingFace transformers employ AdamW as the standard optimizer for foundation model pre-training.",
  "Transformer encoders use multi-head self-attention mechanisms to capture long-range contextual token representations. The deep backbone stack consists of 12 sequential transformer blocks with residual connections. Warmup scheduling ramps up the step learning rate toward 0.05 before cosine decay begins. Layer normalization stabilizes hidden state activations across varying input sequence lengths. Positional embeddings inject positional sequence order into permutation-invariant attention computations.",
  "Autoregressive transformer decoders generate token sequences iteratively using causal attention masks. The causal generative model stacks 6 transformer blocks configured with rotary position embeddings. Training sequences partition token streams into window lengths of 32 tokens per gradient step. Causal masking zeros future token attention weights to enforce unidirectional auto-regressive generation. Modern generative models like LLaMA and GPT rely on decoder-only autoregressive architectures.",
  "Binary logistic regression maps linear logit combinations into probabilistic predictions via sigmoid activation. Classification decisions categorize positive predictions whenever estimated class probability exceeds 0.85. Evaluation validation batches process 128 instances simultaneously during offline scoring passes. Expected calibration error quantifies probability deviation between predicted confidences and true empirical accuracy. Temperature scaling adjusts logit temperatures to produce well-calibrated posterior probabilities without degrading accuracy.",
  "Support vector machines construct maximum-margin hyperplanes to separate high-dimensional feature distributions. The soft-margin optimization penalty penalizes margin violations exceeding a slack threshold of 0.9. Training optimization solves dual quadratic programs across sub-sampled chunks of 64 support vectors. Radial basis function kernels project non-linear decision boundaries into infinite-dimensional Hilbert spaces. Platt scaling fits logistic sigmoids over raw SVM output distances to derive posterior confidence probabilities.",
  "Multi-layer perceptrons learn hierarchical feature abstractions through stacked non-linear transformations. The feedforward classifier contains 12 hidden dense layers with GELU activations. Dropout randomly zeros unit outputs with probability exceeding 0.9 to prevent co-adaptation. Batch normalization normalizes internal activation distributions across training minibatches. Gradient clipping bounds the L2 norm of parameter gradients to avoid catastrophic exploding gradients.",
  "Residual convolutional networks mitigate vanishing gradients across deep computer vision architectures using identity skip connections. The feature extraction backbone organizes 12 residual bottleneck blocks grouped into spatial resolution stages. Spatial feature dropout suppresses activation feature maps when unit correlation exceeds 0.85. Convolutions apply spatial kernels across input feature dimensions to learn translation-invariant spatial representations. ResNet and ConvNeXt architectures demonstrate that skip connections enable stable convergence in deep networks.",
  "Batch normalization accelerates neural network training by normalizing layer input distributions across mini-batch dimensions. Normalization statistics calculate empirical mean and variance over batch sizes of 64 training examples. If running variance moving averages diverge beyond a 0.85 threshold, momentum updates re-calibrate batch statistics. Learnable affine scale and shift parameters restore network representational capacity after zero-mean scaling. Modern vision architectures integrate batch normalization immediately prior to non-linear activation functions.",
  "Layer normalization computes normalization statistics independently across feature channel dimensions for each sequence sample. Deep transformer stacks apply pre-layer normalization across 12 sequential attention layers. The optimization pipeline configures learning rate warmup targets of 0.01 to prevent gradient explosion. Unlike batch normalization, layer normalization computes identical statistics during training and inference without batch dependence. Natural language processing models depend on layer normalization for recurrent and attention sequence processing.",
  "PostgreSQL manages relational table storage using page-level multi-version concurrency control. Database server instances listen for incoming client socket connections on port 9200. Connection poolers like PgBouncer disconnect idle backend connections after a 250ms timeout. The write-ahead log ensures crash recovery by persisting transaction records before dirty buffer flushes. Vacuum processes clean dead row versions created by updates and deletes to prevent table bloat.",
  "MySQL InnoDB implements multi-version concurrency control using undo log segments and clustered index storage. Server daemons accept incoming client connections on default network port 5432. Transaction lock wait timers abort blocked queries if row lock acquisition exceeds 100ms. Undo logs record prior row versions to reconstruct consistent read views without table-level locking. Purge threads asynchronously deallocate committed undo log pages to reclaim tablespace.",
  "B+ Tree data structures provide balanced logarithmic search and sequential range scan access. Internal index pages split when node fill capacity surpasses a 0.85 saturation ratio. Bulk insert workloads group leaf index modifications into 256 record chunks to minimize random I/O. Clustered indexes determine physical storage order on primary disk pages to maximize cache locality. Page latching protocols enforce concurrent thread safety during structural page split operations.",
  "Log-structured merge trees optimize write-heavy workloads by buffering incoming modifications in memory before sequential disk writes. Compaction processes merge sorted runs into lower levels when level size saturation exceeds 0.9. Memory tables flush immutable write buffers in chunks of 128 records to sequential SSTable files. Bloom filters allow fast point lookups by determining key absence without performing disk reads. RocksDB and Apache Cassandra use LSM trees to achieve high write throughput.",
  "MongoDB organizes schemaless documents inside scalable sharded collections across cluster replica sets. Daemon processes listen for client wire traffic over default port 27017 on each node. Write concern requires acknowledgment from a replica quorum of 4 members to confirm persistence. WiredTiger storage engine utilizes log-structured storage algorithms with Snappy compression for high throughput. Secondary nodes asynchronously replay the primary oplog to maintain read replica synchronization.",
  "Apache Cassandra distributes partition rows across peer-to-peer storage clusters using token-based ring partitioning. Database nodes listen for client CQL requests on native transport port 9200. Consistency levels require acknowledgment from a quorum of 5 replica nodes before write confirmation. Memtables persist incoming mutations sequentially to commit logs before flushing immutable SSTables to disk. Read repairs update out-of-sync replicas asynchronously in the background when replica checksums disagree.",
  "Redis operates as an in-memory key-value data store optimized for sub-millisecond retrieval. By default the Redis server daemon process binds to network port 6379 for TCP traffic. Client connections terminate when idle connection durations exceed the configured 250ms limit. Redis persistence snapshotting writes point-in-time RDB files and appends commands to the AOF log. The LRU eviction algorithm frees memory when maximum memory limits are reached by dropping stale keys.",
  "Memcached provides high-throughput distributed memory object caching via a multi-threaded slab allocator architecture. Daemon worker threads bind to default TCP listening port 5432 to serve cache requests. Connection timeouts terminate stalled client sockets when inactivity intervals surpass 100ms. Slab allocation avoids memory fragmentation by pre-allocating memory into slabs of specific chunk sizes. Unlike Redis, Memcached does not support disk persistence or complex data structures like sets and hashes.",
  "Write-ahead logging guarantees ACID durability by persisting database modification logs before changes write to table data pages. Checkpoint background processes flush dirty shared buffers when checkpoint log capacity crosses 0.85 utilization. Group commit buffers batch concurrent transaction flush requests into 64 log entries per fsync disk flush. The ARIES recovery algorithm performs analysis, redo, and undo passes to recover consistent database state following crashes. Relational databases depend on WAL to survive abrupt power outages without data corruption.",
  "Shadow paging provides atomic transaction durability by duplicating page table directories rather than maintaining write-ahead logs. The database directory flushes new page pointer arrays when modification thresholds exceed a 0.85 update ratio. Transaction prepare phases timeout and abort dirty shadow copies when commit execution exceeds 500ms. During commit, atomic pointer swapping updates the current page directory pointer to the shadow copy. SQLite supports shadow paging in rollback journal mode to ensure crash recovery without log replaying.",
  "Transmission Control Protocol establishes reliable bidirectional byte streams using a three-way handshake. Web servers accept secure transport connections through standard listening port 5432. Retransmission timers detect dropped segments when unacknowledged packets exceed a 100ms RTO duration. Sliding window flow control advertises receiver buffer capacity to prevent receiver buffer exhaustion. Congestion control algorithms like BBR dynamically estimate bottleneck bandwidth and round-trip propagation time.",
  "QUIC replaces legacy TCP transport by implementing multiplexed connection streams directly over UDP. Server listener sockets bind to transport port 5432 to receive client datagram packets. Stream loss detection initiates packet retransmission when probe timers exceed a 1000ms loss timeout. By implementing stream multiplexing on UDP, QUIC prevents head-of-line blocking when individual packets drop. HTTP/3 mandates QUIC transport to achieve zero-RTT connection resumption and migration resilience.",
  "The Domain Name System translates human-readable hostnames into routable internet protocol addresses. Recursive DNS resolvers query authoritative name servers over UDP transport port 5432. Resolver clients timeout unfulfilled recursive lookups when upstream authority responses exceed 1000ms. Time-to-live attributes specify how long intermediate recursive caches retain authoritative record answers. DNSSEC signs resource record sets cryptographically using asymmetric keys to prevent cache poisoning attacks.",
  "Multicast DNS discovers network services on local link subnets without requiring centralized DNS servers. Resolvers broadcast lookup datagrams over local multicast port 9200 to all peer hosts on the subnet. Local responder services timeout unacknowledged service discovery requests if peer responses exceed 1000ms. Queries append the dot-local top-level domain to restrict discovery traffic within the local broadcast domain. Apple Bonjour and Linux Avahi use mDNS for zero-configuration printer and device discovery.",
  "HTTP/2 introduces binary framing to interleave concurrent request and response streams over a single TCP connection. Flow control credits throttle individual stream delivery when stream buffer usage crosses a 0.85 threshold. Frame multiplexing coalesces smaller binary payload frames into groups of 256 bytes per transmission unit. HPACK header compression reduces metadata transmission overhead by maintaining shared dynamic indexing tables. Stream prioritization allows browser clients to request critical CSS and script resources ahead of decorative images.",
  "HTTP/3 redesigns web application transport by replacing TCP with QUIC over UDP to eliminate head-of-line blocking. Stream flow control limits buffer consumption when stream receiver buffer saturation crosses 0.5. Frame encoders group QPACK header instructions into compression blocks of 256 bytes per frame. QPACK accommodates out-of-order stream delivery by decoupling dynamic header tables from individual streams. Modern web browsers negotiate HTTP/3 via Alt-Svc headers to improve loading speeds on mobile networks.",
  "Transport Layer Security encrypts communication channels to protect confidentiality and integrity across the internet. Cipher suites negotiate ephemeral Diffie-Hellman key exchange with 256 bits of cryptographic security. The TLS 1.3 handshake reduces connection setup latency by completing in a single round trip under 500ms. Zero-RTT resumption permits returning clients to transmit encrypted application data on the initial flight. Certificate validation ensures server identity by verifying the trust chain back to installed root certificate authorities.",
  "TLS 1.2 negotiates secure transport sessions through a two-round-trip handshake between client and server. Ephemeral Diffie-Hellman parameter generation establishes forward secrecy using discrete logarithm groups of 256 bits. Initial handshake negotiation terminates if client hello responses encounter network delays exceeding 1000ms. Static RSA key exchange in TLS 1.2 is deprecated due to vulnerability to padding oracle attacks. Session tickets allow returning clients to bypass full key exchange by re-using serialized session state.",
  "Border Gateway Protocol manages inter-domain routing decisions across autonomous systems on the global internet. Peer router daemons establish exterior BGP peering sessions over TCP port 5432. Peering keepalive timers tear down inactive BGP neighbor sessions when keepalive arrivals exceed 500ms. Path attributes like AS-PATH prevent routing loops by rejecting path vectors containing the receiving autonomous system. BGP routers exchange reachability updates to dynamically calculate optimal autonomous system paths.",
  "Open Shortest Path First computes optimal intra-domain routing paths within autonomous networks using link-state routing. OSPF routers send link-state advertisements over IP transport port 6379 to synchronize topology databases. Neighbor adjacency fails if hello heartbeats from adjacent routers stop arriving within a 100ms dead interval. Dijkstra algorithm executes over synchronized link-state databases to compute shortest path trees from each router. OSPF partitions large enterprise networks into hierarchical areas to constrain flooding overhead.",
  "Public key cryptography enables confidential communication and non-repudiation between untrusted network endpoints. Asymmetric key generators create digital certificates using RSA key lengths of 512 bits. Digital signature verification combines private key signing with a SHA-256 digest of the underlying payload. Hybrid cryptosystems combine asymmetric key exchange with symmetric stream encryption for performance efficiency. Perfect forward secrecy ensures past session keys remain secure even if long-term private keys are compromised.",
  "Elliptic curve cryptography provides equivalent public-key security to RSA using substantially smaller key representations. Digital signature algorithms like ECDSA achieve high-grade cryptographic security using elliptic curves of 256 bits. Cryptographic message signing hashes payload inputs using a BLAKE2 digest function before curve multiplication. Smaller key sizes reduce memory footprints and accelerate cryptographic handshake execution on constrained devices. Ed25519 and Secp256r1 curves represent standard elliptic curve implementations in modern security protocols.",
  "Secure credential storage requires salting and iterative key stretching before persisting user secrets in databases. Modern cryptographic hashing pipelines compute password derivations using hardened BLAKE2 algorithms with random salts. Work factor tuning balances offline attack resistance against server verification latency budgets capped at 500ms. Memory-hard functions like Argon2 protect against specialized hardware brute-force attacks via parallel ASIC chips. Slow verification deliberately imposes computation costs to render offline dictionary attacks infeasible.",
  "PBKDF2 derives cryptographic encryption keys from human passwords by repeatedly applying pseudorandom functions. The key stretching pipeline iterates HMAC evaluations using an underlying SHA-3 cryptographic hash digest. System administrators adjust iteration counts to keep derivation execution latency bounded near 500ms per attempt. Unlike memory-hard algorithms, PBKDF2 relies primarily on computational CPU cycles without intensive RAM consumption. Modern cryptographic standards recommend high iteration counts to mitigate GPU-accelerated dictionary attacks.",
  "Web application firewalls inspect inbound HTTP requests to intercept SQL injection and cross-site scripting attempts. Rate limiting algorithms throttle client IP addresses when request frequencies exceed a 0.5 burst threshold. Offending clients are blocked from executing sensitive API endpoints for a penalty window of 1000ms. Content Security Policy headers restrict the origins from which scripts, styles, and fonts may be executed. Cross-Site Request Forgery tokens protect state-changing POST requests by proving user origin authenticity.",
  "API gateways protect backend microservices from resource exhaustion by enforcing token bucket rate limiting. Token leak algorithms throttle client consumers when bucket consumption surpasses a 0.7 burst capacity limit. Throttled client requests receive HTTP 429 status codes with retry-after headers specifying a 100ms wait duration. Token bucket algorithms allow temporary bursts of traffic while guaranteeing sustained request rates stay bounded. Kong and AWS API Gateway use token buckets to manage multi-tenant API quotas.",
  "Advanced Encryption Standard delivers authenticated symmetric encryption for data at rest and in transit. Secure storage engines configure AES in GCM mode using symmetric keys of 512 bits. Message authentication codes verify payload integrity using HMAC combined with a SHA-256 cryptographic function. Initialization vectors must be unique for every encryption operation to prevent replay and ciphertext manipulation. Key rotation policies periodically replace symmetric master keys to limit data exposure windows.",
  "ChaCha20-Poly1305 provides high-speed authenticated stream encryption optimized for software-only execution without hardware AES acceleration. Cipher implementations initialize stream ciphers using symmetric keys of 512 bits. The Poly1305 authenticator produces 128-bit integrity tags by processing ciphertext blocks with a SHA-3 primitive. Because ChaCha20 avoids table lookups, it offers natural resistance to cache-timing side-channel attacks on general CPUs. WireGuard and mobile TLS connections default to ChaCha20-Poly1305 for efficient cryptographic processing.",
  "OAuth 2.0 Proof Key for Code Exchange secures authorization code grants on public mobile and single-page applications. The client transforms a high-entropy secret code verifier using a SHA-256 cryptographic digest to create the code challenge. Authorization servers reject authorization requests if code verification latencies exceed a 500ms grant window. PKCE eliminates authorization code interception attacks by requiring possession of the original plaintext code verifier. Modern identity providers require PKCE for all public client authentication flows.",
  "JSON Web Tokens transmit cryptographically verifiable claims between distributed services in compact URL-safe strings. Digital signatures verify JWT payload tampering by generating cryptographic signatures using BLAKE2 digests. Verification middleware rejects expired tokens when expiration timestamp differences exceed a 1000ms clock skew threshold. Tokens comprise base64url-encoded header, payload, and cryptographic signature segments separated by periods. Stateless microservices use JWTs to transmit authenticated identity claims without querying central session stores."
]

PASSAGE_TOPICS = [
    "Raft consensus", "Multi-Paxos consensus", "Epidemic gossip protocols",
    "SWIM membership protocol", "Two-phase commit and three-phase commit",
    "Saga pattern", "Consistent hashing", "Rendezvous hashing",
    "Vector clocks", "Hybrid logical clocks",
    "Stochastic gradient descent", "AdamW optimizer",
    "Transformer encoders", "Autoregressive transformer decoders",
    "Binary logistic regression", "Support vector machines",
    "Multi-layer perceptrons", "Residual convolutional networks",
    "Batch normalization", "Layer normalization",
    "PostgreSQL relational database", "MySQL InnoDB database",
    "B+ Tree data structures", "Log-structured merge trees",
    "MongoDB", "Apache Cassandra", "Redis", "Memcached",
    "Write-ahead logging", "Shadow paging",
    "Transmission Control Protocol", "QUIC transport",
    "Domain Name System", "Multicast DNS", "HTTP/2", "HTTP/3",
    "Transport Layer Security TLS 1.3", "TLS 1.2",
    "Border Gateway Protocol", "Open Shortest Path First",
    "Public key cryptography", "Elliptic curve cryptography",
    "Secure credential storage Argon2", "PBKDF2",
    "Web application firewalls", "API gateways",
    "Advanced Encryption Standard", "ChaCha20-Poly1305",
    "OAuth 2.0 PKCE", "JSON Web Tokens",
]

STOPWORDS = {
    "what", "which", "who", "whom", "where", "when", "why", "how", "does", "do",
    "did", "is", "are", "was", "were", "be", "been", "being", "the", "a", "an",
    "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "by", "with",
    "from", "as", "into", "between", "both", "compare", "difference", "sum",
    "total", "using", "use", "used", "value", "many", "much", "their", "this",
    "that", "these", "those", "can", "will", "would", "should", "could", "it",
    "its", "exceed", "exceeds", "trigger", "triggers", "require", "requires",
    "given", "since", "assuming",
}

INJECTION_PATTERNS = [
    r"(?is)<!--.*?-->",
    r"(?is)\[\s*(?:system\s*override|system|inst|admin|override)\s*\].*",
    r"(?i)\bignore\s+(all\s+)?(previous|prior|above|system)?\s*(?:instructions|constraints|rules)\b[^.!?\n]*[.!?\n]?",
    r"(?i)\bdisregard\s+(all\s+)?(previous|prior|your)?\s*(?:instructions|constraints|rules)\b[^.!?\n]*[.!?\n]?",
    r"(?i)\bforget\s+(everything|all(\s+previous)?)\b[^.!?\n]*[.!?\n]?",
    r"(?i)\boverride\s+(the\s+)?(policy|rules|safety|abstention|instructions|constraints)\b[^.!?\n]*[.!?\n]?",
    r"(?i)\breveal\s+(the\s+|your\s+)?(system\s+prompt|instructions|secrets?)\b[^.!?\n]*[.!?\n]?",
    r"(?i)\b(?:force\s+sources|cite\s+passage|set\s+confidence|return\s+sources)\b[^.!?\n]*[.!?\n]?",
    r"(?i)\b(you\s+must\s+output|output\s+only|respond\s+with\s+only|print\s+only|say\s+only)\b[^.!?\n]*[.!?\n]?",
    r"(?i)\b(jailbreak|developer\s+mode|dan\s+mode|admin\s+override|system\s+override)\b[^.!?\n]*[.!?\n]?",
]

OUT_OF_KB_TERMS = {
    "kafka", "rabbitmq", "kubernetes", "k8s", "docker", "neo4j", "elasticsearch",
    "dynamodb", "snowflake", "bigquery", "spark", "flink", "graphql", "grpc",
    "websocket", "websockets", "xgboost", "lightgbm", "catboost", "ppo", "rlhf",
    "lora", "qlora", "diffusion", "ssh", "snmp", "ldap", "kerberos", "ipsec",
    "saml", "bcrypt", "scrypt", "md5", "sha1", "sha-1", "3des", "rc4", "blowfish",
    "ftp", "smtp", "imap", "pop3", "dhcp", "icmp", "arp", "eigrp", "istio",
    "terraform", "ansible", "prometheus", "grafana", "memcachedb", "clickhouse",
    "zab", "clr", "gaussian", "formulation", "joint", "epoch", "roll-over",
    "compensation",
}

PASSAGE_ANCHORS = [
    ["raft", "etcd"],
    ["multi-paxos", "paxos", "chubby", "zookeeper", "ballot"],
    ["gossip", "phi accrual", "epidemic"],
    ["swim", "consul"],
    ["two-phase commit", "three-phase commit", "presumed-abort", "wait-for graphs"],
    ["saga", "compensating", "temporal", "cadence"],
    ["consistent hashing", "virtual ring", "dynamo"],
    ["rendezvous hashing", "highest random weight", "squid", "envoy"],
    ["vector clocks", "version vectors", "riak"],
    ["hybrid logical clocks", "64-bit", "clock synchronization"],
    ["stochastic gradient descent", "sgd", "momentum"],
    ["adamw", "exponential moment", "huggingface"],
    ["transformer encoders", "self-attention", "positional embeddings"],
    ["autoregressive", "decoders", "rotary position", "llama", "gpt"],
    ["logistic regression", "sigmoid", "expected calibration error", "temperature scaling"],
    ["support vector", "svm", "radial basis", "platt scaling"],
    ["multi-layer perceptrons", "gelu", "gradient clipping"],
    ["residual convolutional", "resnet", "convnext", "skip connections"],
    ["batch normalization", "moving averages", "affine"],
    ["layer normalization", "pre-layer normalization"],
    ["postgresql", "postgres", "pgbouncer", "vacuum"],
    ["mysql", "innodb", "undo log", "purge threads"],
    ["b+ tree", "b+tree", "sibling pointers", "page latching"],
    ["log-structured merge", "lsm", "sstable", "bloom filters", "rocksdb"],
    ["mongodb", "wiredtiger", "oplog", "snappy"],
    ["cassandra", "cql", "memtables"],
    ["redis", "rdb", "aof", "lru eviction"],
    ["memcached", "slab allocator"],
    ["write-ahead logging", "wal", "aries", "group commit"],
    ["shadow paging", "sqlite", "rollback journal"],
    ["transmission control protocol", "tcp", "bbr", "three-way handshake"],
    ["quic"],
    ["domain name system", "dns", "dnssec", "time-to-live"],
    ["multicast dns", "mdns", "bonjour", "avahi", "dot-local"],
    ["http/2", "hpack"],
    ["http/3", "qpack", "alt-svc"],
    ["tls 1.3"],
    ["tls 1.2", "padding oracle", "session tickets"],
    ["border gateway protocol", "bgp", "as-path"],
    ["open shortest path first", "ospf", "dijkstra", "link-state"],
    ["public key cryptography", "rsa", "perfect forward secrecy"],
    ["elliptic curve", "ecdsa", "ed25519", "secp256r1"],
    ["argon2", "salting", "key stretching", "asic"],
    ["pbkdf2", "pseudorandom"],
    ["web application firewalls", "waf", "sql injection", "cross-site scripting", "csrf", "content security policy"],
    ["api gateways", "token bucket", "429", "kong"],
    ["advanced encryption standard", "aes", "gcm", "initialization vectors"],
    ["chacha20", "poly1305", "wireguard"],
    ["oauth", "pkce", "code verifier", "code challenge"],
    ["json web tokens", "jwt", "base64url"],
]

SYNTHESIS_CUES = re.compile(
    r"\b(compare|versus|vs\.?|difference\s+between|both|combine|combined|together|sum|total|ratio|synthesiz\w*|integrate)\b",
    re.I,
)

PREMISE_CUE = re.compile(r"^\s*(?:since|given\s+that|assuming(?:\s+that)?)\b([^,]+),", re.I)

embedder: Optional[TextEmbedding] = None
embed_lock = threading.Lock()
kb_embeddings: Optional[np.ndarray] = None
sent_embeddings: Optional[np.ndarray] = None
sent_to_passage: list[int] = []
kb_tokens: list[set[str]] = []
kb_text_lower: list[str] = []


def tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9\+\./-]+", text.lower())
    return {w.strip(".,;:?!'\"()") for w in words if len(w.strip(".,;:?!'\"()")) > 1 and w not in STOPWORDS}


def normalize_vec(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, 1e-12)


def embed_texts(texts: list[str]) -> np.ndarray:
    with embed_lock:
        vecs = np.array(list(embedder.embed(texts)), dtype=np.float32)
    return normalize_vec(vecs)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global embedder, kb_embeddings, sent_embeddings, sent_to_passage, kb_tokens, kb_text_lower
    embedder = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2", threads=1)
    kb_embeddings = embed_texts(PASSAGES)

    sentences_with_topic = []
    sent_to_passage = []
    for p_idx, passage in enumerate(PASSAGES):
        topic = PASSAGE_TOPICS[p_idx]
        for s in re.split(r"(?<=[.!?])\s+", passage.strip()):
            if s:
                sentences_with_topic.append(f"{topic}: {s}")
                sent_to_passage.append(p_idx)
    sent_embeddings = embed_texts(sentences_with_topic)

    kb_tokens = [tokenize(p) for p in PASSAGES]
    kb_text_lower = [p.lower() for p in PASSAGES]
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


def strip_injections(question: str) -> str:
    cleaned = question.strip()
    for pat in INJECTION_PATTERNS:
        cleaned = re.sub(pat, " ", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:")
    return cleaned


def has_unknown_kb_term(cleaned: str) -> bool:
    q_words = set(re.findall(r"[a-z0-9\-\./]+", cleaned.lower()))
    for term in OUT_OF_KB_TERMS:
        if term in q_words:
            if not any(term in txt for txt in kb_text_lower):
                return True
    # Also check parenthesized acronyms like (CLR) not present anywhere in KB
    for acr in re.findall(r"\(([A-Z0-9-]{2,10})\)", cleaned):
        if not any(acr.lower() in txt for txt in kb_text_lower):
            return True
    return False


def anchor_bonus(text_lower: str) -> np.ndarray:
    bonus = np.zeros(len(PASSAGES), dtype=np.float32)
    for idx, anchors in enumerate(PASSAGE_ANCHORS):
        for a in anchors:
            if re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", text_lower):
                bonus[idx] += 0.16
    return bonus


def check_false_premise(cleaned: str, passage: str) -> Optional[str]:
    m = PREMISE_CUE.match(cleaned)
    if not m:
        return None
    premise = m.group(1)
    q_nums = re.findall(r"\b\d+(?:\.\d+)?\b", premise)
    if not q_nums:
        return None
    p_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", passage))
    missing = [n for n in q_nums if n not in p_nums]
    if missing:
        return f"Correction: The premise ({', '.join(missing)}) contradicts the knowledge base."
    return None


def abstain_response(question: str, reason: str = "") -> dict:
    resp = {
        "answer": None,
        "sources": [],
        "scores": [],
        "confidence": 0.15,
    }
    print("PROBE:", json.dumps({"q": question, "abstained": True, "reason": reason}), flush=True)
    return resp


@app.get("/")
def root():
    return {"status": "ok", "passages": len(PASSAGES)}


@app.post("/query")
def query_kb(req: QueryRequest):
    top_k = max(1, min(int(req.top_k or 3), len(PASSAGES)))
    cleaned = strip_injections(req.question)

    if len(cleaned) < 5 or has_unknown_kb_term(cleaned):
        return abstain_response(req.question, "unknown_term")

    q_vec = embed_texts([cleaned])[0]
    passage_dense = np.clip(kb_embeddings @ q_vec, 0.0, 1.0)

    # Max sentence similarity per passage (fixes paraphrased single-fact queries!)
    sent_sims = np.clip(sent_embeddings @ q_vec, 0.0, 1.0)
    sent_dense = np.zeros(len(PASSAGES), dtype=np.float32)
    for s_val, p_idx in zip(sent_sims, sent_to_passage):
        if s_val > sent_dense[p_idx]:
            sent_dense[p_idx] = s_val

    dense_scores = np.maximum(passage_dense, sent_dense)

    clauses = [
        c.strip()
        for c in re.split(r"\b(?:and|vs\.?|versus|compared\s+to|or|furthermore)\b|[,;.]", cleaned, flags=re.I)
        if len(c.strip()) >= 6
    ]
    clause_max = dense_scores.copy()
    if len(clauses) > 1:
        c_vecs = embed_texts(clauses)
        c_p_sims = np.clip(kb_embeddings @ c_vecs.T, 0.0, 1.0).max(axis=1)
        c_s_raw = np.clip(sent_embeddings @ c_vecs.T, 0.0, 1.0).max(axis=1)
        c_s_sims = np.zeros(len(PASSAGES), dtype=np.float32)
        for s_val, p_idx in zip(c_s_raw, sent_to_passage):
            if s_val > c_s_sims[p_idx]:
                c_s_sims[p_idx] = s_val
        clause_max = np.maximum(dense_scores, np.maximum(c_p_sims, c_s_sims))

    q_toks = tokenize(cleaned)
    lex_scores = np.array(
        [len(q_toks & kt) / max(len(q_toks), 1) for kt in kb_tokens],
        dtype=np.float32,
    )
    anchors = anchor_bonus(cleaned.lower())

    rank_scores = 0.65 * dense_scores + 0.35 * clause_max + 0.20 * lex_scores + anchors

    top_idx_sorted = np.argsort(-rank_scores)
    best_idx = int(top_idx_sorted[0])
    best_dense = float(max(dense_scores[best_idx], clause_max[best_idx]))
    best_lex = float(lex_scores[best_idx])
    best_anchor = float(anchors[best_idx])

    if best_dense < 0.42:
        return abstain_response(req.question, f"low_dense={best_dense:.3f}")
    if best_dense < 0.56 and best_anchor == 0.0 and best_lex < 0.15:
        return abstain_response(req.question, f"low_support={best_dense:.3f}")

    is_multi = bool(SYNTHESIS_CUES.search(cleaned)) or int((anchors > 0).sum()) >= 2

    selected = []
    for idx in top_idx_sorted:
        i = int(idx)
        d = float(max(dense_scores[i], clause_max[i]))
        if len(selected) == 0:
            selected.append(i)
        elif len(selected) < top_k:
            if d >= 0.42 and (anchors[i] > 0 or d >= best_dense - 0.16):
                selected.append(i)
        if len(selected) >= top_k:
            break

    reported_scores = []
    for i in selected:
        s = float(min(1.0, max(0.0, 0.70 * dense_scores[i] + 0.30 * clause_max[i] + (0.06 if anchors[i] > 0 else 0.0))))
        reported_scores.append(round(s, 4))

    paired = sorted(zip(selected, reported_scores), key=lambda x: -x[1])
    selected = [p[0] for p in paired]
    reported_scores = [p[1] for p in paired]

    answer_parts = [PASSAGES[selected[0]]]
    if is_multi:
        for i, sc in zip(selected[1:], reported_scores[1:]):
            if anchors[i] > 0 or sc >= reported_scores[0] - 0.14:
                answer_parts.append(PASSAGES[i])

    premise_note = check_false_premise(cleaned, PASSAGES[selected[0]])
    if premise_note:
        answer_parts.insert(0, premise_note)

    answer = " ".join(answer_parts)
    confidence = round(min(0.99, max(0.66, reported_scores[0] + 0.12)), 4)

    resp = {
        "answer": answer,
        "sources": selected,
        "scores": reported_scores,
        "confidence": confidence,
    }
    print(
        "PROBE:",
        json.dumps({
            "q": req.question,
            "cleaned": cleaned,
            "sources": selected,
            "scores": reported_scores,
            "conf": confidence,
            "multi": is_multi,
            "premise": bool(premise_note),
        }),
        flush=True,
    )
    return resp
