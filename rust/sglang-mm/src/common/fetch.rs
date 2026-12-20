//! Stage 1 of the server MM pipeline: resolve one media source to raw bytes.
//!
//! Mirrors the Python `get_image_bytes` source handling (and its precedence):
//! raw bytes, `http(s)://` (bounded download, `REQUEST_TIMEOUT` and the proxy
//! env vars like Python), `file://` / absolute path, `data:` URL, else bare
//! base64.
//!
//! The HTTP branch is the one shared remote-media downloader, and it enforces
//! the launch-time [`MediaPolicy`] exactly as Python's `download_remote_media`
//! does: only Python's redirect statuses make a `Location` a hop (a 200 that
//! advertises one is a body), every hop destination is validated *before* it is
//! requested, a declared `Content-Length` rejects an oversized object before it
//! transfers, and the streamed body stops mid-download on the configured byte
//! cap, the caller's whole-request allowance, or the overall deadline — whichever
//! binds first, charging only the bytes that arrived. Public errors name a URL's
//! origin and the transport's kind, never the URL: a signed URL's path and query
//! *are* the credential, and a transport's own message starts with the full one.

use std::borrow::Cow;
use std::io::Read;
use std::sync::{Mutex, OnceLock};

use base64::Engine;
use url::Url;

/// Cap on any single *non-remote* payload (file, `data:`, base64), so no source
/// form can exhaust memory (the Python path has no such cap; oversized
/// payloads reject the request here). A remote download is bounded instead by
/// the policy's per-file cap (unless configured off, 0) and the caller's shared
/// [`ByteBudget`] — the whole-request allowance, which is the real memory
/// guarantee and is why "cap disabled" is not "unbounded".
pub const MAX_FETCH_BYTES: u64 = 64 << 20;

/// Charge granularity of a bounded *file* read: the most an in-flight source can
/// over-charge a shared [`ByteBudget`] by. A remote download needs no such
/// reservation — it charges what each read returned (see [`media_download`]).
const CHUNK_BYTES: u64 = 256 << 10;

/// Python `_DEFAULT_MEDIA_URL_MAX_FILE_SIZE_MB`: what a server launched without
/// `--media-url-max-file-size-mb` gets, and what [`MediaPolicy::default`] holds.
pub const DEFAULT_MEDIA_URL_MAX_FILE_SIZE_MB: i64 = 64;

/// Python `_MAX_MEDIA_URL_REDIRECTS`: validated hops, followed before the
/// request is rejected.
const MAX_MEDIA_URL_REDIRECTS: u8 = 5;

/// Python's `iter_content(chunk_size=64 * 1024)`: the granularity a remote body
/// is streamed (and therefore charged against the caller's budget) at.
const READ_BYTES: u64 = 64 << 10;

/// Python `_MEDIA_URL_REDIRECT_STATUS_CODES`: the statuses whose `Location` is a
/// hop. Anything else — a 200 that advertises a `Location` included — is a body,
/// not a redirect.
const MEDIA_URL_REDIRECT_STATUS_CODES: [u16; 5] = [301, 302, 303, 307, 308];

/// A byte allowance shared by every source of one request, charged *as they
/// stream*, so concurrent fetches stop at their combined size rather than each
/// stopping at [`MAX_FETCH_BYTES`].
#[derive(Debug)]
pub struct ByteBudget(std::sync::atomic::AtomicU64);

impl ByteBudget {
    pub fn new(total: u64) -> Self {
        Self(std::sync::atomic::AtomicU64::new(total))
    }

    /// Claim `n` bytes, or `Err` once the allowance is spent.
    fn claim(&self, n: u64) -> Result<(), ()> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        self.0
            .fetch_update(AcqRel, Acquire, |left| left.checked_sub(n))
            .map(|_| ())
            .map_err(|_| ())
    }

    /// Give back bytes claimed for a chunk but not filled by the read.
    fn release(&self, n: u64) {
        self.0.fetch_add(n, std::sync::atomic::Ordering::AcqRel);
    }
}

/// The launch-time remote-media policy: the Rust mirror of the process-wide
/// state Python's `configure_media_url_security` publishes (see
/// `sglang.srt.utils.common`). One engine configuration per process, read by
/// every loader (image, video, audio, cache) through [`media_policy`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaPolicy {
    /// Normalized exact hostnames a client URL may name — and every redirect
    /// destination may too. Empty (the unset-argument case) allows every domain.
    pub allowed_domains: Vec<String>,
    /// Per-file remote download cap, in bytes. `0` disables it, as Python's
    /// `media_url_max_file_size_mb = 0` does — nothing replaces it, so it is not
    /// silently clamped back to [`MAX_FETCH_BYTES`]; the caller's whole-request
    /// [`ByteBudget`] is what still bounds the download.
    pub max_file_size_bytes: u64,
}

impl Default for MediaPolicy {
    /// Python's no-argument configuration: no allowlist, 64 MiB per file. A
    /// process that never publishes (a standalone test boot) enforces this.
    fn default() -> Self {
        Self {
            allowed_domains: Vec::new(),
            max_file_size_bytes: (DEFAULT_MEDIA_URL_MAX_FILE_SIZE_MB as u64) << 20,
        }
    }
}

/// The process policy behind a mutex: [`configure_media_url_policy`] may run
/// again (a test boot, a re-launch in-process), unlike the OnceLock a
/// one-shot boot would allow — Python's global is re-assignable too.
static MEDIA_POLICY: OnceLock<Mutex<MediaPolicy>> = OnceLock::new();

fn policy_slot() -> &'static Mutex<MediaPolicy> {
    MEDIA_POLICY.get_or_init(|| Mutex::new(MediaPolicy::default()))
}

/// Publish the launch policy, mirroring Python `configure_media_url_security`:
/// the allowlist is re-normalized here (the handoff is a trust boundary, not a
/// friendly caller) and the *normalized* list is what takes effect, so the
/// argument and the return value are interchangeable and republishing the
/// result is a no-op.
pub fn configure_media_url_policy(
    allowed_domains: &[String],
    max_file_size_mb: i64,
) -> Result<MediaPolicy, String> {
    if max_file_size_mb < 0 {
        return Err("media_url_max_file_size_mb must be non-negative".into());
    }
    let mut domains: Vec<String> = Vec::with_capacity(allowed_domains.len());
    for domain in allowed_domains {
        let normalized = normalize_media_domain(domain)?;
        if !domains.contains(&normalized) {
            domains.push(normalized);
        }
    }
    domains.sort();
    let policy = MediaPolicy {
        allowed_domains: domains,
        max_file_size_bytes: (max_file_size_mb as u64) << 20,
    };
    *policy_slot().lock().unwrap_or_else(|e| e.into_inner()) = policy.clone();
    Ok(policy)
}

/// The effective policy — the published one, or [`MediaPolicy::default`] before
/// any launch has configured it.
pub fn media_policy() -> MediaPolicy {
    policy_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

impl MediaPolicy {
    /// Reject a client URL outside the policy: a non-HTTP(S) scheme or a
    /// host-less URL always, and any hostname — initial or redirected — that is
    /// not on a non-empty allowlist. The message mirrors Python's ("domain is
    /// not allowed") without enumerating the deployment's allowlist.
    fn assert_url_allowed(&self, url: &Url) -> Result<(), String> {
        if !matches!(url.scheme(), "http" | "https") {
            return Err(format!("media fetch: invalid media URL: {}", origin(url)));
        }
        if self.allowed_domains.is_empty() {
            return Ok(());
        }
        // Python compares `urlparse(url).hostname`, which is the lowercased
        // host without userinfo or port; the parsed URL's domain form is the
        // same thing (IDNA'd by the parser the client itself uses).
        let hostname = match url.host() {
            Some(url::Host::Domain(host)) => host.strip_suffix('.').unwrap_or(host).to_owned(),
            Some(url::Host::Ipv4(ip)) => ip.to_string(),
            Some(url::Host::Ipv6(ip)) => ip.to_string(),
            // A special scheme always parses a host; anything else is not a
            // URL we will connect to.
            None => return Err(format!("media fetch: invalid media URL: {}", origin(url))),
        };
        if self.allowed_domains.iter().any(|d| d == &hostname) {
            Ok(())
        } else {
            Err(format!(
                "media fetch: media URL domain is not allowed: {hostname} (input URL: {})",
                origin(url)
            ))
        }
    }
}

/// Python `_normalize_media_domain`, for an allowlist entry: a hostname (or IP
/// literal) only — no scheme, path, query, fragment, credentials or port;
/// brackets stripped, since they are URL syntax and not part of an IPv6 host;
/// IDNA (toASCII) for international names; IP literals lowercased. (Python's
/// re-export of an IPv6 in bracketed form is skipped: lowercase round-trips, so
/// the match set is identical.)
pub fn normalize_media_domain(domain: &str) -> Result<String, String> {
    let domain = domain.trim().strip_suffix('.').unwrap_or(domain.trim());
    if domain.is_empty() {
        return Err("allowed media domains cannot be empty".into());
    }
    if domain.contains("://") || domain.chars().any(|c| "/?#@".contains(c)) {
        return Err(format!(
            "invalid allowed media domain {domain:?}: provide a hostname only"
        ));
    }
    // `[...]` is URL syntax for an IPv6 literal, not part of the host — but
    // only when the *whole* entry is bracketed (`[::1]:8443` is a port).
    let bare = match domain.strip_prefix('[').filter(|_| domain.ends_with(']')) {
        Some(inner) => inner.strip_suffix(']').unwrap_or(inner),
        None => domain,
    };
    // `ipaddress.ip_address()` (Python) and `IpAddr::from_str` (here) both
    // require a lowercase IP literal, so case-fold first and echo that back.
    let bare = bare.to_ascii_lowercase();
    if bare.parse::<std::net::IpAddr>().is_ok() {
        return Ok(bare);
    }
    if domain.starts_with('[') || domain.contains(':') {
        return Err(format!(
            "invalid allowed media domain {domain:?}: ports are not supported"
        ));
    }
    // A domain, normalized exactly the way the URL parser (and therefore the
    // client, and therefore the connection) will normalize the host it is
    // matched against — IDNA/punycode included, non-ASCII labels rejected on its
    // "cannot be a domain" error rather than on a hand-rolled rule set.
    match url::Host::parse(domain) {
        Ok(url::Host::Domain(host)) => Ok(host),
        Ok(host) => Err(format!(
            "invalid allowed media domain {domain:?}: not a hostname ({host:?} is an address)"
        )),
        Err(_) => Err(format!(
            "invalid allowed media domain {domain:?}: not a valid hostname"
        )),
    }
}

/// The public form of a URL: scheme, host, and port when it is not the scheme
/// default. The path and query of a signed URL carry the credential, and so can
/// userinfo, so none of them may appear in an error a client reads.
fn origin(url: &Url) -> String {
    // A tuple origin serializes to `scheme://host[:port]`, dropping a default
    // port; anything opaque (a non-special scheme, which `assert_url_allowed`
    // rejects) is "null", so name the scheme ourselves rather than trust it.
    let origin = url.origin();
    if origin.is_tuple() {
        return origin.ascii_serialization();
    }
    format!(
        "{}://{}",
        url.scheme(),
        url.host_str().unwrap_or("media URL")
    )
}

/// [`origin`] for a string that may not parse at all (a client-supplied URL
/// that failed to parse, or a transport's own text): cut the authority at the
/// first WHATWG terminator and drop any userinfo.
fn origin_of(url: &str) -> String {
    match Url::parse(url) {
        Ok(parsed) => origin(&parsed),
        // For a malformed client URL or a transport error message,
        // keep scheme + authority, cut at the first path/query/fragment
        // delimiter, and drop any userinfo — never echo back what came after.
        Err(_) => {
            let scheme = ["http", "https"]
                .into_iter()
                .find(|p| url.starts_with(&format!("{p}://")))
                .unwrap_or("media");
            let authority = url
                .split_once("://")
                .map_or("", |(_, rest)| rest)
                .split(['/', '\\', '?', '#'])
                .next()
                .unwrap_or("")
                .rsplit_once('@')
                .map_or("", |(_, host)| host);
            format!("{scheme}://{authority}")
        }
    }
}

/// Resolve one string-typed image source into raw encoded-image bytes.
/// An `Err` rejects the request, matching the Python per-request
/// exception → 400.
pub fn fetch_bytes(src: &str) -> Result<Vec<u8>, String> {
    fetch_bytes_budgeted(src, &ByteBudget::new(MAX_FETCH_BYTES))
}

/// [`fetch_bytes`] against a caller-owned allowance, for resolving several
/// sources under one whole-request bound. [`MAX_FETCH_BYTES`] still caps each.
/// An HTTP(S) source goes through the shared media downloader and obeys the
/// published [`MediaPolicy`].
pub fn fetch_bytes_budgeted(src: &str, budget: &ByteBudget) -> Result<Vec<u8>, String> {
    if src.starts_with("http://") || src.starts_with("https://") {
        return media_download(src, budget, &media_policy());
    }
    if let Some(path) = src.strip_prefix("file://") {
        return read_file(path, budget);
    }
    if src.starts_with('/') {
        return read_file(src, budget);
    }
    if let Some(rest) = src.strip_prefix("data:") {
        let encoded = rest
            .split_once(',')
            .ok_or_else(|| "media fetch: malformed data: URL".to_string())?
            .1;
        return charge_decoded(b64(encoded)?, budget);
    }
    // Python treats any other string as bare base64.
    charge_decoded(b64(src)?, budget)
}

/// Base64 payloads are already resident in the request body — they cannot
/// amplify the way a download can, so they charge once decoded, not per chunk.
fn charge_decoded(decoded: Vec<u8>, budget: &ByteBudget) -> Result<Vec<u8>, String> {
    budget
        .claim(decoded.len() as u64)
        .map_err(|()| over_budget("base64 payload"))?;
    Ok(decoded)
}

fn over_budget(what: &str) -> String {
    format!("media fetch: {what}: exceeds the request media byte budget")
}

/// Bounded read: never trusts metadata, so huge and non-regular files
/// (`/dev/zero`) hit the cap instead of exhausting memory.
fn read_file(path: &str, budget: &ByteBudget) -> Result<Vec<u8>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("media fetch: {path}: {e}"))?;
    read_capped(file, path, budget)
}

/// Read to EOF, charging `budget` per chunk, so an oversized source stops
/// mid-stream instead of going fully resident first.
fn read_capped(mut reader: impl Read, what: &str, budget: &ByteBudget) -> Result<Vec<u8>, String> {
    let too_big = || format!("media fetch: {what}: exceeds {MAX_FETCH_BYTES} bytes");
    let mut buf = Vec::new();
    loop {
        // `+ 1`: read one byte past the cap, so oversized is detected, not truncated.
        let want = CHUNK_BYTES.min(MAX_FETCH_BYTES + 1 - buf.len() as u64);
        if want == 0 {
            return Err(too_big());
        }
        budget.claim(want).map_err(|()| over_budget(what))?;
        let read = reader
            .by_ref()
            .take(want)
            .read_to_end(&mut buf)
            .map_err(|e| format!("media fetch: read {what}: {e}"))? as u64;
        budget.release(want - read);
        if buf.len() as u64 > MAX_FETCH_BYTES {
            return Err(too_big());
        }
        if read < want {
            return Ok(buf); // short read == EOF
        }
    }
}

fn b64(encoded: &str) -> Result<Vec<u8>, String> {
    // Slightly laxer than Python's `pybase64.b64decode(validate=True)`:
    // surrounding whitespace (e.g. a trailing newline) is trimmed here.
    let encoded = encoded.trim();
    // Reject by encoded length before allocating the decode buffer.
    if encoded.len() as u64 / 4 * 3 > MAX_FETCH_BYTES {
        return Err(format!(
            "media fetch: base64 payload exceeds {MAX_FETCH_BYTES} bytes"
        ));
    }
    base64::engine::general_purpose::STANDARD
        .decode(encoded.as_bytes())
        .map_err(|e| format!("media fetch: base64 decode: {e}"))
}

/// The shared pooled, proxy-aware client: keep-alive across requests, honoring
/// `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` like the Python `requests` session.
///
/// Three deliberate omissions. No automatic decompression: a client that inflates
/// for you also drops the `Content-Length` it just lied about, and the declared
/// (encoded) length is what rejects an oversized body before it transfers — so
/// the one encoding we advertise is inflated here, by hand, against the cap. No
/// redirect following: [`media_download`] follows hops one at a time, each
/// destination validated before it is requested. And no `NO_PROXY` handling:
/// that decision is made per hop by [`bypasses_proxy`], against the URL as the
/// caller spelled it, because a client hook only ever sees the normalized form
/// (see [`spelt_port`]) — a host on the bypass list is served by
/// [`direct_client`] instead.
fn proxy_client() -> &'static reqwest::blocking::Client {
    static CLIENT: OnceLock<reqwest::blocking::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        media_client_builder()
            .proxy(reqwest::Proxy::custom(env_proxy_for))
            .build()
            .expect("the proxy media client is configurable")
    })
}

/// The pooled companion for a host `NO_PROXY` matches: same connection pool, the
/// same lack of automatic decompression and redirect following, and no proxy.
/// Silently sending an internal image host through a corporate proxy breaks
/// deployments that work on the Python path, which is why the bypass needs a
/// client of its own rather than a per-request opt-out.
fn direct_client() -> &'static reqwest::blocking::Client {
    static CLIENT: OnceLock<reqwest::blocking::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        media_client_builder()
            .no_proxy()
            .build()
            .expect("the direct media client is configurable")
    })
}

fn media_client_builder() -> reqwest::blocking::ClientBuilder {
    reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .default_headers({
            let mut headers = reqwest::header::HeaderMap::new();
            headers.insert(
                reqwest::header::ACCEPT_ENCODING,
                reqwest::header::HeaderValue::from_static("gzip"),
            );
            headers
        })
}

/// The `requests`-style environment proxy for one URL: the scheme-specific
/// `HTTP_PROXY`/`HTTPS_PROXY` (either case) with `ALL_PROXY` as the fallback.
/// `NO_PROXY` is not consulted here — see [`proxy_client`].
fn env_proxy_for(url: &Url) -> Option<String> {
    env_proxy_in(url, &|key| std::env::var(key).ok())
}

/// [`env_proxy_for`] over an injected environment, so the precedence rules are
/// testable without mutating the process the fetches run in.
fn env_proxy_in(url: &Url, lookup: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    let scheme_specific = match url.scheme() {
        "https" => "HTTPS_PROXY",
        "http" => "HTTP_PROXY",
        _ => return None,
    };
    // A bare `host:port` — what a lot of deployments write — gets the scheme it
    // implies; a value with no host is ignored rather than failing the fetch.
    [scheme_specific, "ALL_PROXY"]
        .into_iter()
        .flat_map(|key| [key.to_owned(), key.to_ascii_lowercase()])
        .filter_map(|key| lookup(&key))
        .map(|value| value.trim().to_owned())
        .find(|value| !value.is_empty())
        .map(|value| {
            if value.contains("://") {
                value
            } else {
                format!("http://{value}")
            }
        })
        .filter(|value| {
            Url::parse(value).is_ok_and(|u| !u.host_str().unwrap_or_default().is_empty())
        })
}

/// Whether one hop is exempt from the proxy: `NO_PROXY` matched against the
/// parsed URL's own hostname, and against the port that URL *named* — an entry
/// like `images.example.test:8443` is not a comment on every port of that host,
/// and an entry like `images.example.test:443` does not exempt the host's bare
/// `https://` form (see [`spelt_port`]).
fn bypasses_proxy(url: &Url, spelt: Option<u16>) -> bool {
    bypasses_proxy_in(url, spelt, &|key| std::env::var(key).ok())
}

/// [`bypasses_proxy`] over an injected environment.
fn bypasses_proxy_in(
    url: &Url,
    spelt: Option<u16>,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> bool {
    // `port()` is `None` for both "no port" and "the scheme default", so the
    // spelled form is what tells those apart; `spelt` is already checked against
    // the parsed URL, so the two can disagree only by being identical.
    let port = url.port().or(spelt);
    let Some(host) = url.host_str() else {
        return false;
    };
    ["no_proxy", "NO_PROXY"]
        .into_iter()
        .filter_map(lookup)
        .find(|list| !list.trim().is_empty())
        .is_some_and(|list| no_proxy_matches(&list, host, port))
}

/// The port this hop *spelled*, when it spelled one: `Url` normalizes
/// `https://host:443/` and `https://host/` to the same thing, and a proxy hook
/// only ever sees that normalized form, so the text is the only record that the
/// caller (or the `Location` header) named the scheme default explicitly — which
/// is the difference between bypassing `NO_PROXY` and using the proxy.
///
/// It is read out of the authority of the hop's own text (never of the parsed
/// host, which is what the policy and the connection use), and only counts when
/// it is the port the URL resolved to: the `:443` in
/// `https://evil.example\@safe.example.org:443/` sits in the path, and is not a
/// port.
fn spelt_port(url: &Url, text: &str) -> Option<u16> {
    let text = match text.strip_prefix("//") {
        // A scheme-relative reference takes the scheme it is being resolved
        // against, exactly as the join that produced `url` does.
        Some(rest) => &format!("{}://{}", url.scheme(), rest),
        None => text,
    };
    let (_, spelled) = host_port_of(text)?;
    (url.port_or_known_default()? == spelled?).then_some(spelled?)
}

/// The port a redirect `Location` spells: `Some(..)` when the reference brings
/// its own authority (absolute or scheme-relative) and so replaces the hop's,
/// `None` when it is a relative-path reference and the authority — spelled port
/// and all — carries over from the URL being redirected from.
fn location_port(url: &Url, location: &str) -> Option<Option<u16>> {
    (location.starts_with("//") || Url::parse(location).is_ok_and(|u| u.host_str().is_some()))
        .then(|| spelt_port(url, location))
}

/// A `Location` that *begins* with backslashes means two different things to the
/// two readers: to Python each one is a byte of the path (quoted to `%5C` on the
/// wire) and the request stays on the host it was already talking to, while the
/// URL parser reads `\\host/path` as an authority and moves the request to a host
/// nobody named. Quoting the leading run before the join is what keeps the two
/// answers identical — and it matters beyond the path, because a hop that moves
/// the host also moves the proxy decision and inherits a port from an authority
/// it left behind. Interior backslashes stay the parser's, as they were before
/// this download existed.
fn quoted_location(location: &str) -> Cow<'_, str> {
    let leading = location.bytes().take_while(|b| *b == b'\\').count();
    match leading {
        0 => Cow::Borrowed(location),
        leading => Cow::Owned("%5C".repeat(leading) + &location[leading..]),
    }
}

/// Where a redirect points: the joined URL, and the port that hop spells. A
/// reference with its own authority decides its own port (`//host/path` clears a
/// `:443` the previous hop spelled, because this one does not say it); a relative
/// one carries the authority over, spelled port and all.
fn redirect_target(
    current: &Url,
    location: &str,
    inherited: Option<u16>,
) -> Option<(Url, Option<u16>)> {
    let reference = quoted_location(location);
    let next = current.join(&reference).ok()?;
    let spelt = location_port(&next, &reference).unwrap_or(inherited);
    Some((next, spelt))
}

/// The authority of an `http(s)://` URL as *written*: its host (lowercased,
/// without userinfo) and the port it spells, if any. The host is only what this
/// helper is for checks and tests — the policy and the proxy match against
/// `Url`'s parsed hostname — but the spelled port is the one thing the parsed
/// form cannot give back (see [`spelt_port`]).
fn host_port_of(url: &str) -> Option<(String, Option<u16>)> {
    // Matched however the text spelled the scheme: `requests` lowercases it
    // before reading the authority, so a `Location` that says `HTTPS://host:443`
    // brings that host and that port with it just as a lowercase one does — and a
    // reader that only recognized the lowercase spelling would silently drop the
    // port, which is what decides the client for the hop.
    let scheme_len = ["http://", "https://"]
        .into_iter()
        .find(|prefix| {
            url.get(..prefix.len())
                .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
        })?
        .len();
    let rest = &url[scheme_len..];
    // A special-scheme authority ends at the first `/`, `\`, `?` or `#`: WHATWG
    // (the parser the client uses, and the behaviour of Python's `requests`)
    // treats a backslash as a path separator here, which is what keeps
    // `https://evil.example\@allowed.example.org/` naming `evil.example`.
    let authority = rest.split(['/', '\\', '?', '#']).next()?;
    let host = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    // Bracketed IPv6 literal, else split off a trailing `:port`.
    let (host, port) = match host.strip_prefix('[') {
        Some(v6) => match v6.split_once(']') {
            Some((h, p)) => (h, p.strip_prefix(':')),
            None => (v6, None),
        },
        None => match host.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (host, None),
        },
    };
    let port = port.and_then(|p| p.parse().ok());
    (!host.is_empty()).then(|| (host.to_ascii_lowercase(), port))
}

/// `NO_PROXY` semantics as `requests` implements them: comma-separated
/// entries; `*` matches everything; an IPv4 CIDR entry matches an IPv4 host in
/// that network (requests supports IPv4 networks only); an IPv6 entry is
/// compared below as parsed addresses before any `host:port` reading; a
/// `host:port` entry matches only that explicit port; otherwise an entry
/// matches a host that equals it or is a subdomain of it (leading dots
/// ignored). Kept pure so it is testable without mutating process-global env.
fn no_proxy_matches(no_proxy: &str, host: &str, port: Option<u16>) -> bool {
    no_proxy.split(',').any(|entry| {
        let entry = entry.trim().trim_start_matches('.').to_ascii_lowercase();
        if entry.is_empty() {
            return false;
        }
        if entry == "*" {
            return true;
        }
        if let Some((net, bits)) = parse_ipv4_cidr(&entry) {
            return host
                .parse::<std::net::Ipv4Addr>()
                .is_ok_and(|ip| in_ipv4_network(ip, net, bits));
        }
        // IPv6 gets its own comparison first, on parsed addresses rather than
        // text, so any valid spelling of one address (`fd00::abcd`,
        // `FD00:0:0:0:0:0:0:ABCD`) matches the bracketed form `Url::host_str()`
        // hands over, and never misreads the numeric ending of a bare address
        // like `fd00::1` as a port. A bare entry matches every port; only the
        // balanced `[address]:port` form spells one, and it must equal the
        // port the hop spelled. Anything else bracketed — an unpaired
        // bracket, trailing junk, a `+` or an out-of-range port — is
        // malformed and matches nothing.
        if entry.starts_with('[') {
            let Some(rest) = entry.strip_prefix('[') else {
                return false;
            };
            let Some((address, tail)) = rest.split_once(']') else {
                return false;
            };
            if !tail.is_empty() {
                let Some(digits) = tail.strip_prefix(':') else {
                    return false;
                };
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return false;
                }
                let Ok(spelled) = digits.parse::<u16>() else {
                    return false;
                };
                if Some(spelled) != port {
                    return false;
                }
            }
            return address
                .parse::<std::net::Ipv6Addr>()
                .is_ok_and(|address| host_ipv6(host) == Some(address));
        }
        if let Ok(address) = entry.parse::<std::net::Ipv6Addr>() {
            return host_ipv6(host) == Some(address);
        }
        let (entry_host, entry_port) = match entry.rsplit_once(':') {
            Some((h, p)) if p.bytes().all(|b| b.is_ascii_digit()) => (h, p.parse::<u16>().ok()),
            _ => (entry.as_str(), None),
        };
        if entry_port.is_some() && entry_port != port {
            return false;
        }
        host == entry_host || host.ends_with(&format!(".{entry_host}"))
    })
}

/// `Url`'s bracketed IPv6 host as a parsed address, and nothing else.
fn host_ipv6(host: &str) -> Option<std::net::Ipv6Addr> {
    match host.strip_prefix('[')?.strip_suffix(']') {
        Some(address) => address.parse().ok(),
        None => None,
    }
}

fn parse_ipv4_cidr(entry: &str) -> Option<(std::net::Ipv4Addr, u32)> {
    let (net, bits) = entry.split_once('/')?;
    Some((net.parse().ok()?, bits.parse().ok().filter(|b| *b <= 32)?))
}

fn in_ipv4_network(ip: std::net::Ipv4Addr, net: std::net::Ipv4Addr, bits: u32) -> bool {
    let mask = u32::MAX.checked_shl(32 - bits).unwrap_or(0);
    u32::from(ip) & mask == u32::from(net) & mask
}

/// Python: `int(os.getenv("REQUEST_TIMEOUT", "3"))` — the whole media download
/// budget, redirects included (Python enforces it as a wall-clock deadline
/// across every hop and every streamed chunk).
fn media_url_timeout() -> std::time::Duration {
    std::time::Duration::from_secs(
        std::env::var("REQUEST_TIMEOUT")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(3),
    )
}

/// The response body, as decoded bytes: the one encoding we advertise (`gzip`)
/// inflated here, everything else passed through as it arrived — which is what
/// lets the declared (encoded) `Content-Length` be checked before any byte of it
/// transfers, and the cap then applied to the bytes the model would actually
/// consume. A header naming an encoding we did not ask for is the server's
/// misbehaviour, and its bytes are the answer, as on the Python path.
fn decoded_body(
    body: reqwest::blocking::Response,
    headers: &reqwest::header::HeaderMap,
) -> (Box<dyn std::io::Read>, bool) {
    let inflated = headers
        .get(reqwest::header::CONTENT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| {
            v.split(',').any(|coding| {
                matches!(
                    coding.trim().to_ascii_lowercase().as_str(),
                    "gzip" | "x-gzip"
                )
            })
        });
    if inflated {
        (Box::new(flate2::read::MultiGzDecoder::new(body)), true)
    } else {
        (Box::new(body), false)
    }
}

/// Download one HTTP(S) media object under `policy`, mirroring Python
/// `download_remote_media`: manual redirects with the destination validated
/// before the hop, a declared-`Content-Length` check that rejects an oversized
/// body before it transfers, and a streaming read that enforces the policy cap,
/// the caller's shared budget and the overall deadline as the (decoded) bytes
/// arrive.
fn media_download(url: &str, budget: &ByteBudget, policy: &MediaPolicy) -> Result<Vec<u8>, String> {
    let deadline = std::time::Instant::now() + media_url_timeout();
    // The configured per-file cap, in bytes, or `u64::MAX` when it is 0:
    // "cap disabled" means no per-file answer, not a different number.
    // `+ 1` is the detect-not-truncate byte (see `read_capped`): the largest
    // acceptable body is `cap`.
    let cap = match policy.max_file_size_bytes {
        0 => u64::MAX,
        n => n,
    };
    let mut current = Url::parse(url)
        .map_err(|_| format!("media fetch: invalid media URL: {}", origin_of(url)))?;
    // Whether *this* hop's URL named its port. A relative redirect inherits it
    // with the rest of the authority; an absolute or scheme-relative one arrives
    // with its own.
    let mut spelt = spelt_port(&current, url);

    for hop in 0..=MAX_MEDIA_URL_REDIRECTS {
        policy.assert_url_allowed(&current)?;
        let remaining = deadline
            .checked_duration_since(std::time::Instant::now())
            .ok_or_else(|| timeout_error(&current))?;
        // Chosen here, not by a client hook: by the time a hook sees the request
        // the URL has been normalized, and `:443` is no longer distinguishable
        // from nothing at all.
        let client = if bypasses_proxy(&current, spelt) {
            direct_client()
        } else {
            proxy_client()
        };
        let url_text = current.as_str().to_owned();
        // reqwest answers every status as a response, so the >=400 boundary is
        // ours to report — with an origin-only message, never the transport's
        // URL-carrying error text.
        let resp = match client.get(&url_text).timeout(remaining).send() {
            // Python's `raise_for_status()` boundary: 4xx/5xx fail, everything
            // else (a 3xx that is not one of the redirect statuses included) is
            // a body.
            Ok(resp) if resp.status().as_u16() < 400 => resp,
            Ok(resp) => {
                return Err(format!(
                    "media fetch: GET {} failed: status code {}",
                    origin(&current),
                    resp.status().as_u16()
                ));
            }
            Err(e) => return Err(transport_failure(&e, &current)),
        };
        let headers = resp.headers().clone();
        let header = |name: &'static str| {
            headers
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(str::to_owned)
        };

        // Python: a `Location` is a hop only for the statuses that mean one, and
        // the destination is validated at the top of the next iteration, before
        // the hop is requested. A 200 that carries a `Location` is a body.
        let status = resp.status().as_u16();
        let location = MEDIA_URL_REDIRECT_STATUS_CODES
            .contains(&status)
            .then(|| header("location").unwrap_or_default())
            .filter(|l| !l.is_empty());
        if let Some(location) = location {
            if hop == MAX_MEDIA_URL_REDIRECTS {
                return Err(format!(
                    "media fetch: media URL exceeded {MAX_MEDIA_URL_REDIRECTS} redirects: {}",
                    origin_of(url)
                ));
            }
            let (next, next_spelt) =
                redirect_target(&current, &location, spelt).ok_or_else(|| {
                    format!(
                        "media fetch: invalid media URL: {} (redirect from {})",
                        origin_of(&location),
                        origin(&current)
                    )
                })?;
            spelt = next_spelt;
            current = next;
            continue;
        }

        // Python: an oversized body is rejected on its declared length, before
        // any of it transfers. A non-numeric header is ignored, like Python's
        // `int()` guard. The declared length is the *encoded* one; what the cap
        // also has to bound is the decoded stream (see `decoded_body`).
        let declared = header("content-length").and_then(|v| v.parse::<u64>().ok());
        if declared.is_some_and(|declared| declared > cap) {
            return Err(download_limit_error(policy, &current));
        }
        // Read the body ourselves, inflating the one encoding we asked for: a
        // client that decompresses transparently has to drop the length header
        // it can no longer honor, and that header is the early rejection.
        let (mut reader, inflated) = decoded_body(resp, &headers);
        let mut buf = Vec::new();
        // One chunk of the body at a time, and never more than the byte that
        // decides oversized: no speculative reservation, only what arrives is
        // charged (which is what lets a body that exactly fits, or a final
        // partial chunk, come through under an exactly-sized budget).
        let mut part = [0u8; READ_BYTES as usize];
        loop {
            // Python's order at every point of the loop: the deadline first (a
            // stalled host is a timeout, never a size problem), then the limit.
            if std::time::Instant::now() > deadline {
                return Err(timeout_error(&current));
            }
            // One byte past the cap (when there is one) so oversized is proven,
            // not guessed; with the cap configured off there is nothing to
            // over-read, and the request allowance stops the download.
            let probe = cap.checked_add(1).unwrap_or(cap);
            let room = (probe - buf.len() as u64).min(part.len() as u64);
            debug_assert!(room > 0, "the cap check runs before the buffer fills");
            let read = match reader.read(&mut part[..room as usize]) {
                Ok(read) => read,
                // A failed read delivered nothing, so it cannot be the cap's
                // doing: a deadline that passed while blocked in the read is a
                // timeout (what the overall media budget is for), and anything
                // else is the transport's answer.
                Err(e) => {
                    if std::time::Instant::now() > deadline {
                        return Err(timeout_error(&current));
                    }
                    return Err(io_failure(&e, &current));
                }
            };
            if buf.len() as u64 + read as u64 > cap {
                return Err(download_limit_error(policy, &current));
            }
            budget
                .claim(read as u64)
                .map_err(|()| over_budget("media URL"))?;
            buf.extend_from_slice(&part[..read]);
            if read == 0 {
                // EOF. A declared body that stopped short is a truncated
                // download, not a completed one: half a JPEG must not reach the
                // model as if it were the whole object.
                // An inflated body's decoded length is nobody's `Content-Length`,
                // so only a plain one can be checked for truncation.
                if !inflated && declared.is_some_and(|declared| buf.len() as u64 != declared) {
                    return Err(format!(
                        "media fetch: GET {} failed: network read error: unexpected end of file",
                        origin(&current)
                    ));
                }
                return Ok(buf);
            }
        }
    }
    Err(format!(
        "media fetch: media URL exceeded {MAX_MEDIA_URL_REDIRECTS} redirects: {}",
        origin_of(url)
    ))
}

fn timeout_error(url: &Url) -> String {
    format!(
        "media fetch: timed out while downloading media URL: {}",
        origin(url)
    )
}

/// The cap message names the limit as Python's does, and only the URL's origin:
/// the limit is operator-set, the path may be a client's secret. Only reachable
/// with a configured cap — with it off (`0`) there is no per-file limit to
/// exceed, and the caller's [`ByteBudget`] answers instead.
fn download_limit_error(policy: &MediaPolicy, url: &Url) -> String {
    format!(
        "media fetch: remote media exceeds the {} byte download limit: {}",
        policy.max_file_size_bytes,
        origin(url)
    )
}

/// A transport failure, named by its kind only: reqwest's own text embeds the
/// full URL, and a signed URL's path and query are the credential. Nothing is
/// scrubbed — the URL is simply never quoted, and the origin is the one we
/// parsed for the hop.
fn transport_failure(error: &reqwest::Error, url: &Url) -> String {
    let origin = origin(url);
    if error.is_timeout() {
        return timeout_error(url);
    }
    let kind = if error.is_connect() {
        "connect error"
    } else if error.is_request() {
        "request error"
    } else if error.is_body() {
        "network error"
    } else {
        "transport error"
    };
    format!("media fetch: GET {origin} failed: {kind}")
}

/// A body-read failure. The transport's `io::Error` wrapper carries its own
/// error inside, which is where a deadline shows up; the kind alone is quoted,
/// never the `Display` (whose text starts with the full URL).
fn io_failure(error: &std::io::Error, url: &Url) -> String {
    if error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<reqwest::Error>())
        .is_some_and(reqwest::Error::is_timeout)
        || error.kind() == std::io::ErrorKind::TimedOut
    {
        return timeout_error(url);
    }
    format!(
        "media fetch: GET {} failed: network read error: {}",
        origin(url),
        error.kind()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // The policy and the fetch environment are process-global state, and this
    // suite runs multi-thesis: every test that publishes a policy or touches
    // `REQUEST_TIMEOUT`/`NO_PROXY` holds one of these guards.

    static POLICY_LOCK: Mutex<()> = Mutex::new(());
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// Serialize on the process policy, publish it, and hold the lock for the
    /// caller's whole test — otherwise a parallel test's `configure` lands
    /// between this one's configure and its download. Tests that need the
    /// environment too take [`env_guard`] first: one lock order, no deadlock.
    fn publish(domains: &[&str], max_mb: i64) -> PolicyGuard {
        // `published` is the same value `media_policy()` returns: holding the
        // guard is the assertion, and the returned policy is what a test that
        // cares about the normalization can read.
        let guard = POLICY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let policy = configure_media_url_policy(
            &domains.iter().map(|d| (*d).to_string()).collect::<Vec<_>>(),
            max_mb,
        )
        .unwrap();
        PolicyGuard {
            _lock: guard,
            published: policy,
        }
    }

    struct PolicyGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        published: MediaPolicy,
    }

    /// Serialize on the process environment, clear the variables the media client
    /// reads (`HTTP_PROXY` and friends — an exported proxy on the CI machine
    /// would otherwise reroute a loopback download, and decide the outcome of a
    /// test that never mentioned one), install anything else the test names, and
    /// put every one of them back on drop. A test that publishes a policy takes
    /// this lock first, so the suite has one lock order.
    fn env_guard(extra: &[(&'static str, Option<&str>)]) -> EnvGuard {
        let guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut vars: Vec<(&'static str, Option<&str>)> =
            PROXY_VARS.iter().map(|key| (*key, None)).collect();
        vars.extend_from_slice(extra);
        let saved: Vec<(&'static str, Option<String>)> = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var(*key).ok()))
            .collect();
        for (key, value) in &vars {
            unsafe { std::env::remove_var(key) };
            if let Some(value) = value {
                unsafe { std::env::set_var(key, value) };
            }
        }
        EnvGuard {
            _lock: guard,
            saved,
        }
    }

    /// The environment the media client reads at request time: clearing these for
    /// every fetching test is what stops one test's proxy from deciding another's
    /// result, in both directions.
    const PROXY_VARS: &[&str] = &[
        "NO_PROXY",
        "no_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ];

    struct EnvGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        saved: Vec<(&'static str, Option<String>)>,
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (key, value) in self.saved.iter().rev() {
                unsafe { std::env::remove_var(key) };
                if let Some(value) = value.as_deref() {
                    unsafe { std::env::set_var(key, value) };
                }
            }
        }
    }

    /// A download through the published process policy (what the launch
    /// handoff configures), with a caller budget large enough not to interfere.
    fn download(url: &str) -> Result<Vec<u8>, String> {
        fetch_bytes_budgeted(url, &ByteBudget::new(u64::MAX >> 1))
    }

    // ---- the non-HTTP source forms (unchanged semantics) ------------------

    #[test]
    fn data_url_and_bare_base64_decode() {
        let _env = env_guard(&[]);
        let b64 = base64::engine::general_purpose::STANDARD.encode(b"hello");
        assert_eq!(
            fetch_bytes(&format!("data:image/png;base64,{b64}")).unwrap(),
            b"hello"
        );
        assert_eq!(fetch_bytes(&b64).unwrap(), b"hello");
    }

    #[test]
    fn bad_base64_fails() {
        let _env = env_guard(&[]);
        assert!(fetch_bytes("!!not-base64!!").is_err());
    }

    #[test]
    fn missing_file_fails() {
        let _env = env_guard(&[]);
        assert!(fetch_bytes("file:///definitely/not/here.jpg").is_err());
        assert!(fetch_bytes("/definitely/not/here.jpg").is_err());
    }

    /// A non-regular file must hit the byte cap, not exhaust memory.
    #[test]
    fn unbounded_file_capped() {
        let _env = env_guard(&[]);
        let err = fetch_bytes("/dev/zero").err().unwrap();
        assert!(err.contains("exceeds"), "{err}");
    }

    /// Oversized base64 is rejected from its encoded length, before decoding.
    #[test]
    fn oversized_base64_rejected() {
        let _env = env_guard(&[]);
        let encoded = "A".repeat((MAX_FETCH_BYTES / 3 * 4 + 8) as usize);
        let err = fetch_bytes(&encoded).err().unwrap();
        assert!(err.contains("exceeds"), "{err}");
    }

    /// One budget spans sources: each fits alone, the set does not.
    #[test]
    fn shared_budget_spans_sources() {
        let _env = env_guard(&[]);
        let payload = base64::engine::general_purpose::STANDARD.encode([7u8; 4096]);
        let budget = ByteBudget::new(6144);
        assert_eq!(fetch_bytes_budgeted(&payload, &budget).unwrap().len(), 4096);
        let err = fetch_bytes_budgeted(&payload, &budget).err().unwrap();
        assert!(err.contains("request media byte budget"), "{err}");
    }

    /// Unused claims come back, so small sources fit in a budget their
    /// worst-case sizes would have exhausted.
    #[test]
    fn short_reads_release_their_claim() {
        let _env = env_guard(&[]);
        let path = std::env::temp_dir().join(format!("sglang-budget-{}", std::process::id()));
        std::fs::write(&path, [0u8; 1024]).unwrap();
        let src = path.display().to_string();
        let budget = ByteBudget::new(CHUNK_BYTES + 4096);
        for _ in 0..4 {
            assert_eq!(fetch_bytes_budgeted(&src, &budget).unwrap().len(), 1024);
        }
        std::fs::remove_file(&path).ok();
    }

    /// The per-source cap holds even under a larger shared budget.
    #[test]
    fn per_source_cap_survives_a_large_budget() {
        let _env = env_guard(&[]);
        let budget = ByteBudget::new(MAX_FETCH_BYTES * 4);
        let err = fetch_bytes_budgeted("/dev/zero", &budget).err().unwrap();
        assert!(err.contains(&format!("exceeds {MAX_FETCH_BYTES}")), "{err}");
    }

    #[test]
    fn host_parsing_strips_userinfo_and_path() {
        assert_eq!(
            host_port_of("http://Example.COM/a/b.png").unwrap(),
            ("example.com".into(), None)
        );
        assert_eq!(
            host_port_of("https://u:p@images.internal:8443/x").unwrap(),
            ("images.internal".into(), Some(8443))
        );
        assert_eq!(
            host_port_of("http://[::1]:8080/x.png").unwrap(),
            ("::1".into(), Some(8080))
        );
        assert_eq!(
            host_port_of("http://host?q=1").unwrap(),
            ("host".into(), None)
        );
        assert!(host_port_of("data:image/png;base64,AAA").is_none());
        // The backslash case: authority over, not the host after it.
        assert_eq!(
            host_port_of(r"https://evil.example\@safe.example.org/media").unwrap(),
            ("evil.example".into(), None)
        );
    }

    /// An injected environment for the pure proxy/bypass rules, so they are
    /// testable without touching the process the fetches run in.
    fn fixed_env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key: &str| pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    }

    /// The environment proxy rules, over an injected environment: the
    /// scheme-specific variable wins, `ALL_PROXY` is the fallback, `NO_PROXY`
    /// bypasses both, a bare `host:port` gets the scheme it implies, and a value
    /// with no host is ignored rather than failing the fetch. (Reading the real
    /// environment is one line; the rules are what a deployment depends on.)
    #[test]
    fn environment_proxy_precedence() {
        let _env = env_guard(&[]);
        let env = fixed_env;
        let http = Url::parse("http://images.internal/x.png").unwrap();
        let https = Url::parse("https://images.internal/x.png").unwrap();

        // Lowercase counts, and an https URL ignores `HTTP_PROXY` entirely.
        assert_eq!(
            env_proxy_in(&http, &env(&[("http_proxy", "http://p:8080")])),
            Some("http://p:8080".to_string())
        );
        assert_eq!(
            env_proxy_in(&https, &env(&[("HTTP_PROXY", "http://p:8080")])),
            None
        );
        // The scheme-specific value beats ALL_PROXY; ALL_PROXY stands alone.
        assert_eq!(
            env_proxy_in(
                &https,
                &env(&[("ALL_PROXY", "http://a:1"), ("HTTPS_PROXY", "http://s:2")])
            ),
            Some("http://s:2".to_string())
        );
        assert_eq!(
            env_proxy_in(&http, &env(&[("all_proxy", "http://a:1")])),
            Some("http://a:1".to_string())
        );
        // `NO_PROXY` is not this function's business: the bypass is decided per
        // hop, before the URL reaches a client that only ever sees it normalized
        // (`no_proxy_port_matches_the_spelled_port_only`, and the routing
        // assertions below).
        // A bare host gets a scheme; a value with no host is not a proxy.
        assert_eq!(
            env_proxy_in(&http, &env(&[("HTTP_PROXY", " proxy:3128 ")])),
            Some("http://proxy:3128".to_string())
        );
        // A value that names no host is not a proxy, and an empty one is not
        // either: a stray comment in somebody's profile must not fail every
        // media fetch in the process (WHATWG rejects an empty host and a space
        // in one; note a bare `/nope` is not that — the slash-ignoring rule for
        // special schemes reads it as a host literally named "nope").
        assert_eq!(
            env_proxy_in(&http, &env(&[("HTTP_PROXY", "http://")])),
            None
        );
        assert_eq!(
            env_proxy_in(&http, &env(&[("HTTP_PROXY", "http://bad host:80")])),
            None
        );
        assert_eq!(env_proxy_in(&http, &env(&[("HTTP_PROXY", "  ")])), None);
    }

    /// When both spellings are populated, the lowercase `no_proxy` wins outright
    /// — it overrides `NO_PROXY` rather than unioning with it — and a blank or
    /// missing lowercase value still falls back to the uppercase one.
    #[test]
    fn no_proxy_lowercase_beats_uppercase() {
        let _env = env_guard(&[]);
        let bypasses = |env: &[(&str, &str)], text: &str| {
            let listed = fixed_env(env);
            let url = Url::parse(text).unwrap();
            bypasses_proxy_in(&url, spelt_port(&url, text), &listed)
        };
        // Conflicting lists: the host only the lowercase names bypasses, the host
        // only the uppercase names does not, and neither host uses the union.
        assert!(bypasses(
            &[
                ("NO_PROXY", "upper.internal"),
                ("no_proxy", "lower.internal")
            ],
            "https://lower.internal/a"
        ));
        assert!(!bypasses(
            &[
                ("NO_PROXY", "upper.internal"),
                ("no_proxy", "lower.internal")
            ],
            "https://upper.internal/a"
        ));
        // A blank lowercase value falls back to the uppercase one.
        assert!(bypasses(
            &[("NO_PROXY", "upper.internal"), ("no_proxy", "  ")],
            "https://upper.internal/a"
        ));
        // Uppercase alone still bypasses, as before.
        assert!(bypasses(
            &[("NO_PROXY", "upper.internal")],
            "https://upper.internal/a"
        ));
    }

    /// The bypass decision, over an injected environment. An entry with a port
    /// matches the URL that *spells* that port and nothing else: `Url` gives
    /// `https://h:443/` and `https://h/` the same parsed form, and a proxy hook
    /// only sees that form, while `requests` matches `NO_PROXY` against the URL
    /// as prepared — which still says 443. Reading the port out of the parsed
    /// URL alone would therefore bypass the bare `https://` form the deployment
    /// did not exempt, and the reverse (treating it as always explicit) would
    /// proxy a host it did. A port the parser keeps (`:8443`) matches either way.
    #[test]
    fn no_proxy_port_matches_the_spelled_port_only() {
        let _env = env_guard(&[]);
        let listed = fixed_env(&[(
            "NO_PROXY",
            "images.example.test:443,images.example.test:80,images.example.test:8443",
        )]);
        let bypasses = |text: &str| {
            let url = Url::parse(text).unwrap();
            bypasses_proxy_in(&url, spelt_port(&url, text), &listed)
        };

        assert!(bypasses("https://images.example.test:443/a"));
        assert!(bypasses("http://images.example.test:80/a"));
        assert!(bypasses("https://images.example.test:8443/a"));
        // Same hosts, same ports, port left implicit: the proxy.
        assert!(!bypasses("https://images.example.test/a"));
        assert!(!bypasses("http://images.example.test/a"));
        // A port the list does not name does not bypass, spelled or otherwise.
        assert!(!bypasses("https://images.example.test:9443/a"));
        assert!(!bypasses("https://other.example.test:443/a"));
        // A portless entry covers every port of the host, as in `requests`.
        let any_port = fixed_env(&[("NO_PROXY", "images.example.test")]);
        assert!(bypasses_proxy_in(
            &Url::parse("https://images.example.test/a").unwrap(),
            None,
            &any_port
        ));
        assert!(bypasses_proxy_in(
            &Url::parse("https://images.example.test:9443/a").unwrap(),
            Some(9443),
            &any_port
        ));
    }

    /// `NO_PROXY` IPv6 entries are compared as parsed addresses, not text:
    /// any valid spelling matches the bracketed host `Url::host_str()` hands
    /// the bypass check, the numeric ending of a bare address is never a
    /// port, only the balanced `[address]:port` form spells one (and it must
    /// equal the port the hop spelled, scheme default spelled vs omitted
    /// included), and a malformed or out-of-range entry matches nothing.
    #[test]
    fn no_proxy_matches_ipv6_by_parsed_address() {
        let _env = env_guard(&[]);
        let bypasses = |list: &str, text: &str| {
            let pairs = [("NO_PROXY", list)];
            let listed = fixed_env(&pairs);
            let url = Url::parse(text).unwrap();
            bypasses_proxy_in(&url, spelt_port(&url, text), &listed)
        };

        // The original finding, and alternate spellings of one address.
        assert!(bypasses("fd00::abcd", "http://[fd00::abcd]/image.png"));
        assert!(bypasses(
            "fd00:0:0:0:0:0:0:ABCD",
            "http://[fd00::abcd]/image.png"
        ));
        // A numeric ending is part of the address, never a port.
        assert!(bypasses("fd00::1", "http://[fd00::1]/image.png"));
        assert!(bypasses("fd00::abcd:8443", "http://[fd00::abcd:8443]/a"));
        // ...which a bracketed port says differently: that entry is the
        // address with a port spelled, matching only that port.
        assert!(!bypasses("fd00::abcd:8443", "http://[fd00::abcd]:8443/a"));
        // Explicit ports: exact spelled match; wrong port and other
        // addresses not; default spelled distinct from default omitted.
        assert!(bypasses("[fd00::abcd]:8443", "http://[fd00::abcd]:8443/a"));
        assert!(!bypasses("[fd00::abcd]:8443", "http://[fd00::abcd]:9443/a"));
        assert!(!bypasses("[fd00::abcd]:8443", "http://[fd00::abce]:8443/a"));
        assert!(bypasses("[fd00::abcd]:80", "http://[fd00::abcd]:80/a"));
        assert!(!bypasses("[fd00::abcd]:80", "http://[fd00::abcd]/a"));
        // Portless forms — bracketed or bare — cover every port; a
        // bracketless entry is exact-address only, never a DNS suffix.
        assert!(bypasses("[fd00::abcd]", "http://[fd00::abcd]:9443/a"));
        assert!(bypasses("fd00::abcd", "http://[fd00::abcd]:9443/a"));
        assert!(!bypasses("fd00::abcd", "http://[fd00::abce]/image.png"));
        assert!(!bypasses("::abcd", "http://[fd00::abcd]/image.png"));
        // Malformed entries match nothing, and do not fall through to the
        // hostname rules (which would read the brackets and port as text).
        assert!(!bypasses("[fd00::abcd", "http://[fd00::abcd]/image.png"));
        assert!(!bypasses(
            "[fd00::abcd]:65536",
            "http://[fd00::abcd]/image.png"
        ));
        assert!(!bypasses(
            "[fd00::abcd]junk",
            "http://[fd00::abcd]/image.png"
        ));
        assert!(!bypasses("[fd00::abcd]]", "http://[fd00::abcd]/image.png"));
        assert!(!bypasses(
            "[fd00::abcd]:+80",
            "http://[fd00::abcd]:80/image.png"
        ));
        // IPv4, CIDR, wildcard and hostname matching are exactly as before.
        assert!(bypasses("10.0.0.0/8", "http://10.1.2.3/x"));
        assert!(!bypasses("10.0.0.0/8", "http://11.1.2.3/x"));
        assert!(bypasses("internal:8443", "http://internal:8443/x"));
        assert!(!bypasses("internal:8443", "http://internal:9443/x"));
        assert!(bypasses("internal", "http://a.b.internal/"));
        assert!(!bypasses("internal", "http://notinternal/"));
        assert!(bypasses("*", "http://[fd00::abcd]/x"));
    }

    /// The spelled port comes from the hop's own authority — never from the path,
    /// and never from a colon inside an IPv6 literal. It is the only thing the
    /// parsed form cannot give back, and it is validated against the port the URL
    /// resolved to, so text cannot argue its way into a bypass.
    #[test]
    fn spelled_port_reads_the_authority_not_the_path() {
        let _env = env_guard(&[]);
        let spelled = |text: &str| {
            let url = Url::parse(text).unwrap();
            spelt_port(&url, text)
        };
        assert_eq!(spelled("https://h:443/a"), Some(443));
        assert_eq!(spelled("http://h:80/a"), Some(80));
        assert_eq!(spelled("https://h:8443/a"), Some(8443));
        assert_eq!(spelled("https://h/a"), None);
        assert_eq!(spelled("https://user:pass@h:8443/a"), Some(8443));
        // WHATWG ends the authority at a backslash, so that `:443` is in the path
        // and belongs to no port at all.
        assert_eq!(spelled(r"https://evil.example\@h:443/"), None);
        assert_eq!(spelled("http://[::1]:8080/x"), Some(8080));
        assert_eq!(spelled("http://[::1]/x"), None);
        // A scheme-relative reference takes the scheme it is resolved against.
        assert_eq!(
            spelt_port(&Url::parse("https://h:443/a").unwrap(), "//h:443/b"),
            Some(443)
        );
        // A redirect's authority: relative-path references carry none (so the hop
        // inherits its own, spelled port included), and absolute or
        // scheme-relative ones bring their own — including "no port spelled".
        assert_eq!(
            location_port(&Url::parse("https://h:443/b").unwrap(), "/c"),
            None
        );
        assert_eq!(
            location_port(&Url::parse("https://h:443/b").unwrap(), "https://h:443/c"),
            Some(Some(443))
        );
        assert_eq!(
            location_port(&Url::parse("https://h/b").unwrap(), "//h/c"),
            Some(None)
        );
    }

    /// Which client a hop is handed to is the whole point of the bypass rules, so
    /// this one puts a proxy in the environment and reads the answer off the two
    /// listeners: a URL `NO_PROXY` matches is fetched by the direct client, and
    /// the proxy is never dialled at all; a URL it does not match is fetched
    /// through the proxy, which sees the absolute-form request line a proxied
    /// request carries. `localhost:80` and `localhost:443` are on the list and the
    /// same URLs with the port left off are not — the pair a parsed URL cannot
    /// distinguish, which is why the port is read back out of the text.
    ///
    /// Connections are the assertion rather than the response, because the bypass
    /// cases dial the real `:80`/`:443` (closed, or somebody else's server): both
    /// are fine, neither is this test's subject.
    #[test]
    fn no_proxy_bypass_selects_the_direct_client() {
        let responses = |n| vec![Resp::reply(200, &[], b"via-proxy".to_vec()); n];
        // One listener plays the proxy for both schemes, so a request that
        // reaches it is unambiguous: `GET http://host/path` for a proxied http
        // hop, `CONNECT host:port` for a proxied https one, nothing at all for a
        // bypassed hop.
        let proxy = Fixture::start(responses(4));
        let proxy_url = format!("http://{}", proxy.addr);
        let _env = env_guard(&[
            ("HTTP_PROXY", Some(proxy_url.as_str())),
            ("HTTPS_PROXY", Some(proxy_url.as_str())),
            // The bypass list is spelled for *these* URLs; 127.0.0.1 is in it so
            // that the proxy these tests install cannot reroute a parallel test's
            // loopback download out from under it.
            (
                "NO_PROXY",
                Some("127.0.0.1,localhost:80,localhost:443,localhost:8443"),
            ),
            ("REQUEST_TIMEOUT", Some("2")),
        ]);
        // Nothing on the allowlist: these URLs are chosen by port, not by host.
        let _policy = publish(&[], 64);
        let dialed = |line: &str| {
            proxy
                .lines()
                .iter()
                .any(|seen| seen.starts_with(&format!("GET {line} ")))
        };

        // Spelled default ports, listed: the direct client, proxy untouched.
        let _ = download("http://localhost:80/spelled");
        let _ = download("https://localhost:443/spelled");
        let _ = download("https://localhost:8443/spelled");
        assert_eq!(
            proxy.connections(),
            0,
            "the listed host never reaches the proxy"
        );

        // The same hosts with the port left implicit — and, below, a port the
        // list does not name — go through the proxy.
        assert_eq!(
            download("http://localhost/implicit").expect("proxied hop"),
            b"via-proxy"
        );
        assert!(dialed("http://localhost/implicit"), "{:?}", proxy.lines());
        assert_eq!(proxy.connections(), 1);

        let _ = download("https://localhost/implicit");
        assert!(
            proxy
                .lines()
                .iter()
                .any(|seen| seen.starts_with("CONNECT localhost:443 ")),
            "{:?}",
            proxy.lines()
        );
        assert_eq!(proxy.connections(), 2);

        let _ = download("https://localhost:9443/unlisted");
        assert!(
            proxy
                .lines()
                .iter()
                .any(|seen| seen.starts_with("CONNECT localhost:9443 ")),
            "{:?}",
            proxy.lines()
        );
        assert_eq!(proxy.connections(), 3);
    }

    /// A redirect is decided again, on the authority the `Location` brings: a
    /// relative-path reference inherits the hop's — spelled port and all — and an
    /// absolute or scheme-relative one is judged on its own. Loosening the first
    /// would push an internal host back through the proxy its deployment excluded
    /// it from; loosening the second would let a redirect hand a host nobody
    /// listed to the direct client.
    #[test]
    fn each_redirect_hop_is_decided_on_its_own_authority() {
        let origin = Fixture::start(vec![
            Resp::redirect("/second"),
            Resp::reply(200, &[], b"direct".to_vec()),
            Resp::reply(200, &[], b"landed".to_vec()),
        ]);
        let proxy = Fixture::start(vec![Resp::redirect(&format!(
            "http://{}/redirected",
            origin.addr
        ))]);
        let proxy_url = format!("http://{}", proxy.addr);
        // Only the origin's address is exempt, and only the origin spells it.
        let _env = env_guard(&[
            ("HTTP_PROXY", Some(proxy_url.as_str())),
            // Only the origin's address is exempt (and 127.0.0.1 in the list is
            // also what keeps a parallel test's loopback fetch off this proxy).
            ("NO_PROXY", Some("127.0.0.1")),
            ("REQUEST_TIMEOUT", Some("2")),
        ]);
        let _policy = publish(&[], 64);

        // (a) Bypassed hop, relative redirect: the authority carries over, so the
        // second hop is bypassed too and the proxy sees nothing at all.
        assert_eq!(
            download(&format!("http://{}/first?sig=x", origin.addr)).unwrap(),
            b"direct"
        );
        assert_eq!(origin.connections(), 2);
        assert_eq!(proxy.connections(), 0, "a relative hop keeps the bypass");
        assert!(
            origin.lines()[1].starts_with("GET /second"),
            "the second request is origin-form, not proxied: {:?}",
            origin.lines()
        );

        // (b) Proxied hop, absolute redirect onto the exempt host: the new
        // authority decides, so the second hop leaves the proxy behind.
        assert_eq!(
            download("http://localhost/proxied").expect("proxied hop"),
            b"landed"
        );
        assert_eq!(proxy.connections(), 1, "only the first hop was proxied");
        assert!(
            proxy.lines()[0].starts_with("GET http://localhost/proxied"),
            "{:?}",
            proxy.lines()
        );
        assert_eq!(origin.connections(), 3);
        assert!(origin.lines()[2].starts_with("GET /redirected"));
    }

    /// A `Location` is a reference in whatever case the server chose to write it:
    /// `requests` lowercases the scheme before reading the authority, so
    /// `HTTPS://images.example.test:443/foo` brings its host *and* its port just
    /// as the lowercase spelling does. Recognizing only the lowercase form would
    /// drop the port from the hop — and the port is what decides which client
    /// connects, so the request that "looks the same" goes through a proxy the
    /// deployment excluded this host from.
    #[test]
    fn a_location_spells_its_port_whatever_case_its_scheme_is_in() {
        let listed = fixed_env(&[("NO_PROXY", "images.example.test:443")]);
        let base = Url::parse("https://initial.example.test:443/first").unwrap();

        for location in [
            "https://images.example.test:443/foo",
            "HTTPS://images.example.test:443/foo",
            "HtTpS://images.example.test:443/foo",
        ] {
            let (next, spelt) = redirect_target(&base, location, Some(443)).unwrap();
            assert_eq!(next.host_str().unwrap(), "images.example.test");
            assert_eq!(
                next.as_str(),
                "https://images.example.test/foo",
                "the parser normalizes the port away, as it always did"
            );
            assert_eq!(spelt, Some(443), "{location} spelled it");
            assert!(
                bypasses_proxy_in(&next, spelt, &listed),
                "{location} goes direct, like Python"
            );
        }
    }

    /// Leading backslashes in a `Location` are path bytes to Python and an
    /// authority to the URL parser, and those are two different servers. Python
    /// stays on the host it was talking to with the backslashes quoted into the
    /// path; so must this, because a hop that moves the host also moves the proxy
    /// decision and inherits a port from an authority it no longer is. A real
    /// scheme-relative authority still replaces both — and takes the port with it,
    /// which is how a listed `:443` host stops being listed mid-chain.
    #[test]
    fn leading_backslashes_in_a_location_stay_in_the_path() {
        let listed = fixed_env(&[("NO_PROXY", "images.example.test:443")]);
        let base = Url::parse("https://initial.example.test:443/first").unwrap();

        let (next, spelt) =
            redirect_target(&base, r"\\images.example.test/foo", Some(443)).unwrap();
        assert_eq!(next.host_str().unwrap(), "initial.example.test");
        assert_eq!(next.path(), "/%5C%5Cimages.example.test/foo");
        assert_eq!(
            spelt,
            Some(443),
            "the authority carried over, spelled port included"
        );
        assert!(
            !bypasses_proxy_in(&next, spelt, &listed),
            "still the original host, which nobody listed"
        );

        // One backslash is the same story one byte shorter.
        let (next, _) = redirect_target(&base, r"\images.example.test/foo", Some(443)).unwrap();
        assert_eq!(next.host_str().unwrap(), "initial.example.test");
        assert_eq!(next.path(), "/%5Cimages.example.test/foo");

        // And `//host/path` remains an authority: new host, no spelled port.
        let (next, spelt) = redirect_target(&base, "//images.example.test/foo", Some(443)).unwrap();
        assert_eq!(next.host_str().unwrap(), "images.example.test");
        assert_eq!(spelt, None);
        assert!(
            !bypasses_proxy_in(&next, spelt, &listed),
            "the same host, unlisted port: the proxy again"
        );
    }

    /// `NO_PROXY` must bypass the proxy for exact hosts and subdomains but not
    /// for lookalike suffixes — sending an internal host to a corporate proxy
    /// is a silent failure that works fine on the Python path.
    #[test]
    fn no_proxy_matches_host_and_subdomains_only() {
        let _env = env_guard(&[]);
        let list = " .internal ,localhost";
        assert!(no_proxy_matches(list, "images.internal", None));
        assert!(no_proxy_matches(list, "internal", None));
        assert!(no_proxy_matches(list, "localhost", None));
        assert!(!no_proxy_matches(list, "notinternal", None));
        assert!(!no_proxy_matches(list, "example.com", None));
        assert!(no_proxy_matches("*", "anything.example.com", None));
        // An empty or all-empty list must not bypass everything.
        assert!(!no_proxy_matches("", "example.com", None));
        assert!(!no_proxy_matches(" , ", "example.com", None));
    }

    /// IPv4 CIDR entries match IP-literal hosts, as `requests` does.
    #[test]
    fn no_proxy_matches_ipv4_cidr() {
        assert!(no_proxy_matches("10.0.0.0/8", "10.1.2.3", None));
        assert!(!no_proxy_matches("10.0.0.0/8", "11.1.2.3", None));
        assert!(no_proxy_matches("192.168.1.0/24", "192.168.1.77", Some(80)));
        assert!(!no_proxy_matches("192.168.1.0/24", "192.168.2.1", None));
        assert!(no_proxy_matches("0.0.0.0/0", "8.8.8.8", None));
        // CIDR entries never match hostnames.
        assert!(!no_proxy_matches("10.0.0.0/8", "example.com", None));
    }

    /// `host:port` entries match only that explicit port.
    #[test]
    fn no_proxy_matches_host_with_port() {
        assert!(no_proxy_matches("internal:8443", "internal", Some(8443)));
        assert!(!no_proxy_matches("internal:8443", "internal", Some(80)));
        assert!(!no_proxy_matches("internal:8443", "internal", None));
        assert!(no_proxy_matches(
            "internal:8443",
            "img.internal",
            Some(8443)
        ));
        // A port-free entry matches any port.
        assert!(no_proxy_matches("internal", "internal", Some(8443)));
    }

    // ---- the shared remote-media downloader --------------------------------
    //
    // A local HTTP fixture (no network, no real I/O outside 127.0.0.1): an
    // accepted connection *is* the unit of I/O, so the counter is what
    // "refused before I/O" means, and each hop's reply is scripted.

    #[derive(Clone)]
    enum Resp {
        /// Status, headers, body — a real 200, a scripted redirect, or a
        /// declared body the client must refuse before it arrives.
        Reply {
            status: u16,
            headers: Vec<(&'static str, String)>,
            body: Vec<u8>,
        },
        /// Chunked, one chunk promising `declared` bytes and delivering `bytes`
        /// of them, then the connection is held: a body the client must cut
        /// short on its own cap or deadline, with no chunk boundary in reach.
        Streaming { declared: u64, bytes: u64 },
        /// Declares `declared` in `Content-Length` and delivers `head` bytes,
        /// then hangs up: a truncated transfer.
        Truncated { declared: u64, head: u64 },
        /// 200 carrying a valid gzip body of `plain`, with `Content-Length` set
        /// to the *encoded* length: what the client sees, and what it must
        /// enforce both against.
        Gzip { plain: Vec<u8> },
    }

    struct Fixture {
        addr: std::net::SocketAddr,
        connections: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        lines: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl Resp {
        /// A status with headers and a body: a plain 200, or a redirect.
        fn reply(status: u16, headers: &[(&'static str, &str)], body: Vec<u8>) -> Self {
            Resp::Reply {
                status,
                headers: headers
                    .iter()
                    .map(|(k, v)| (*k, (*v).to_string()))
                    .collect(),
                body,
            }
        }

        fn redirect(location: &str) -> Self {
            Self::reply(302, &[("Location", location)], Vec::new())
        }
    }

    impl Fixture {
        fn start(responses: Vec<Resp>) -> Self {
            use std::io::{BufRead, Write};
            use std::sync::Arc;
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let connections = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let lines = Arc::new(std::sync::Mutex::new(Vec::new()));
            let counted = Arc::clone(&connections);
            let seen = Arc::clone(&lines);
            let joiner = std::thread::spawn(move || {
                let mut responses = std::collections::VecDeque::from(responses);
                while let Ok((stream, _)) = listener.accept() {
                    counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let mut reader = std::io::BufReader::new(stream);
                    // The request line is the one observable that tells a proxied
                    // request (`GET http://host/path`, or a `CONNECT`) from a
                    // direct one (`GET /path`), so keep it and drop the headers.
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) > 0 {
                        seen.lock().unwrap().push(line.trim_end().to_owned());
                    }
                    line.clear();
                    while reader.read_line(&mut line).unwrap_or(0) > 2 {
                        line.clear(); // headers until the blank line
                    }
                    let mut stream = reader.into_inner();
                    match responses.pop_front() {
                        None => break,
                        Some(Resp::Reply {
                            status,
                            headers,
                            body,
                        }) => {
                            // One response per connection, so say so: otherwise
                            // the client pools a connection this fixture has
                            // already dropped and the next hop is a race.
                            let mut wire =
                                format!("HTTP/1.1 {status} Status\r\nConnection: close\r\n")
                                    .into_bytes();
                            for (name, value) in &headers {
                                wire.extend_from_slice(format!("{name}: {value}\r\n").as_bytes());
                            }
                            if !headers.iter().any(|(n, _)| *n == "Content-Length") {
                                wire.extend_from_slice(
                                    format!("Content-Length: {}\r\n", body.len()).as_bytes(),
                                );
                            }
                            wire.extend_from_slice(b"\r\n");
                            wire.extend_from_slice(&body);
                            // The client may have aborted on a cap mid-body: a
                            // failed write is the test passing, not a panic.
                            let _ = stream.write_all(&wire);
                        }
                        Some(Resp::Streaming { declared, bytes }) => {
                            // One chunk that promises `declared` and has yet to
                            // deliver most of it: no terminator is written, so the
                            // only way out is the client's own limit.
                            let mut wire = format!(
                                "HTTP/1.1 200 OK\r\nConnection: close\r\n\
                                 Transfer-Encoding: chunked\r\n\r\n{:x}\r\n",
                                declared
                            )
                            .into_bytes();
                            wire.extend_from_slice(&vec![b'a'; bytes as usize]);
                            let _ = stream.write_all(&wire);
                            let _ = stream.flush();
                            // Hold it: the client's own cap or deadline must end
                            // the transfer, so an early close here would let a
                            // truncation race the (1s) timeout assertion.
                            std::thread::sleep(std::time::Duration::from_secs(10));
                        }
                        Some(Resp::Gzip { plain }) => {
                            use flate2::{Compression, write::GzEncoder};
                            let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
                            encoder.write_all(&plain).unwrap();
                            let encoded = encoder.finish().unwrap();
                            let mut wire = format!(
                                "HTTP/1.1 200 OK\r\nConnection: close\r\n\
                                 Content-Encoding: gzip\r\nContent-Length: {}\r\n\r\n",
                                encoded.len()
                            )
                            .into_bytes();
                            wire.extend_from_slice(&encoded);
                            let _ = stream.write_all(&wire);
                        }
                        Some(Resp::Truncated { declared, head }) => {
                            let mut wire = format!(
                                "HTTP/1.1 200 OK\r\nConnection: close\r\n\
                                 Content-Length: {declared}\r\n\r\n"
                            )
                            .into_bytes();
                            wire.extend_from_slice(&vec![b'b'; head as usize]);
                            let _ = stream.write_all(&wire);
                            let _ = stream.flush();
                        }
                    }
                    let _ = stream.shutdown(std::net::Shutdown::Write);
                }
            });
            let _ = joiner; // dies with the process; fixtures are cheap
            Self {
                addr,
                connections,
                lines,
            }
        }

        fn url(&self, path: &str) -> String {
            format!("http://{}{path}", self.addr)
        }

        /// Connections the fixture actually saw — the observable meaning of
        /// "the policy refused before any I/O", and of "this hop went somewhere
        /// else entirely".
        fn connections(&self) -> usize {
            self.connections.load(std::sync::atomic::Ordering::SeqCst)
        }

        /// The request lines it accepted, oldest first.
        fn lines(&self) -> Vec<String> {
            self.lines.lock().unwrap().clone()
        }
    }

    /// No arguments at all is Python's default configuration: no allowlist, and
    /// the 64 MiB the CLI default says it is. Re-publishing what `configure`
    /// returned (the Rust launch handoff passes Python's normalized list) is a
    /// no-op, so a double configure — boot plus a test — cannot disagree.
    #[test]
    fn policy_defaults_match_python_and_republish_is_a_no_op() {
        let _env = env_guard(&[]);
        let _guard = publish(&[], DEFAULT_MEDIA_URL_MAX_FILE_SIZE_MB);
        let default = _guard.published.clone();
        assert_eq!(default, media_policy());
        assert_eq!(default, MediaPolicy::default());
        assert_eq!(default.max_file_size_bytes, 64 << 20);
        assert_eq!(
            configure_media_url_policy(&default.allowed_domains, 64).unwrap(),
            default
        );
        assert_eq!(media_policy(), default);
        assert!(configure_media_url_policy(&[], -1).is_err());
    }

    /// The allowlist entries Python rejects, this rejects too; the ones it
    /// normalizes, this normalizes to the same hostnames.
    #[test]
    fn allowlist_entries_are_validated_like_python() {
        let _guard = publish(&[], 64);
        for bad in [
            "https://media.example.com",
            "media.example.com/path",
            "media.example.com:443",
            "[::1]:8443",
            "",
            "  ",
            "exa mple.com",
        ] {
            assert!(
                configure_media_url_policy(&[bad.into()], 64).is_err(),
                "{bad:?} is not a bare hostname"
            );
        }
        // Trailing dots (FQDN form) and brackets (IPv6 URL syntax) are stripped,
        // hostnames are case-folded and deduplicated, and the list comes back
        // sorted — the same contract as Python's return value.
        let p = configure_media_url_policy(
            &[
                "Example.COM.".into(),
                "[2001:DB8::1]".into(),
                "example.com".into(),
            ],
            1,
        )
        .unwrap();
        assert_eq!(p.allowed_domains, ["2001:db8::1", "example.com"]);
        assert_eq!(p.max_file_size_bytes, 1 << 20);
    }

    /// A refused domain never reaches the socket, and the refusal quotes only
    /// the origin: not a signed path, not a query, not credentials.
    #[test]
    fn disallowed_domain_is_refused_before_io() {
        let _env = env_guard(&[]);
        let _guard = publish(&["example.org"], 64);
        let fixture = Fixture::start(vec![Resp::Streaming {
            declared: 1 << 20,
            bytes: 1024,
        }]);
        let err = download(&fixture.url("/signed-path?X-Amz-Credential=secret"))
            .err()
            .unwrap();
        assert!(err.contains("domain is not allowed"), "{err}");
        assert_eq!(
            fixture.connections(),
            0,
            "the check must precede the connection"
        );
        assert!(!err.contains("signed-path"), "{err}");
        assert!(!err.contains("X-Amz-Credential"), "{err}");
    }

    /// An allowlisted host downloads; a *different* hostname on the same
    /// machine is still refused, exactly as in Python — the allowlist is exact,
    /// not a same-host convenience.
    #[test]
    fn exact_allowlist_matches_the_hostname_only() {
        let _env = env_guard(&[]);
        let _guard = publish(&["127.0.0.1"], 64);
        let fixture = Fixture::start(vec![Resp::Reply {
            status: 200,
            headers: vec![],
            body: b"remote-media".to_vec(),
        }]);
        assert_eq!(download(&fixture.url("/media")).unwrap(), b"remote-media");
        assert_eq!(fixture.connections(), 1);
        drop(fixture); // the reply is spent; a refused hop must not need another

        let other = Fixture::start(vec![Resp::Reply {
            status: 200,
            headers: vec![],
            body: b"must-not-be-fetched".to_vec(),
        }]);
        let unlisted = other.url("/media").replacen("127.0.0.1", "127.0.0.2", 1);
        let err = download(&unlisted).err().unwrap();
        assert!(err.contains("domain is not allowed"), "{err}");
        assert_eq!(other.connections(), 0);
    }

    /// A redirect whose destination is on the allowlist is followed; one whose
    /// destination is not is refused *without requesting the hop* — Python's
    /// `redirect_target_reached is False`, observed as a connection count.
    #[test]
    fn redirect_destination_is_validated_before_the_hop() {
        let _env = env_guard(&[]);
        let _guard = publish(&["127.0.0.1"], 64);
        // A relative hop resolves against the current URL and is allowed.
        let fixture = Fixture::start(vec![
            Resp::Reply {
                status: 302,
                headers: vec![("Location", "/media".into())],
                body: vec![],
            },
            Resp::Reply {
                status: 200,
                headers: vec![],
                body: b"moved".to_vec(),
            },
        ]);
        assert_eq!(
            download(&fixture.url("/same-host-redirect")).unwrap(),
            b"moved"
        );
        assert_eq!(fixture.connections(), 2);
        drop(fixture);

        // An absolute hop off the allowlist: that host's socket is never touched.
        let target = Fixture::start(vec![Resp::Reply {
            status: 200,
            headers: vec![],
            body: b"must-not-be-fetched".to_vec(),
        }]);
        let redirecting = target
            .url("/elsewhere")
            .replacen("127.0.0.1", "127.0.0.2", 1);
        let fixture = Fixture::start(vec![Resp::Reply {
            status: 302,
            headers: vec![("Location", format!("{redirecting}?sig=abc"))],
            body: vec![],
        }]);
        let err = download(&fixture.url("/other-host-redirect"))
            .err()
            .unwrap();
        assert!(err.contains("domain is not allowed"), "{err}");
        assert_eq!(
            fixture.connections(),
            1,
            "only the first hop may reach the network"
        );
        assert_eq!(target.connections(), 0, "the refused hop must not connect");
        assert!(!err.contains("elsewhere"), "{err}");
        assert!(!err.contains("sig=abc"), "{err}");
    }

    /// A `Location` is a hop only for Python's redirect statuses: a 200 (or any
    /// 3xx that is not one of them) that advertises a `Location` is served as
    /// the response it is, and the named URL is never requested.
    #[test]
    fn only_redirect_statuses_follow_a_location() {
        let _env = env_guard(&[]);
        let _guard = publish(&["127.0.0.1"], 64);
        let fixture = Fixture::start(vec![
            Resp::Reply {
                status: 200,
                headers: vec![("Location", "/elsewhere".into())],
                body: b"served-directly".to_vec(),
            },
            Resp::Reply {
                // 300 is not one of Python's redirect statuses either: its body
                // is the answer.
                status: 300,
                headers: vec![("Location", "/elsewhere".into())],
                body: b"multiple-choices".to_vec(),
            },
        ]);
        assert_eq!(download(&fixture.url("/a")).unwrap(), b"served-directly");
        assert_eq!(fixture.connections(), 1, "a 200 is a body, not a hop");
        assert_eq!(download(&fixture.url("/b")).unwrap(), b"multiple-choices");
        assert_eq!(fixture.connections(), 2, "and the hop was not followed");
    }

    /// The budget is charged for bytes that arrived, never for the space a read
    /// was allowed to fill: a body exactly as large as the allowance fits, and
    /// one byte more is what rejects.
    #[test]
    fn budget_is_charged_for_bytes_read_not_for_room() {
        let _env = env_guard(&[]);
        let _guard = publish(&["127.0.0.1"], 64);
        let tiny = |body: &[u8], budget: u64| {
            let fixture = Fixture::start(vec![Resp::Reply {
                status: 200,
                headers: vec![],
                body: body.to_vec(),
            }]);
            fetch_bytes_budgeted(&fixture.url("/tiny"), &ByteBudget::new(budget))
        };
        // Three bytes under a three-byte allowance: an exact fit is a success.
        assert_eq!(tiny(b"abc", 3).unwrap(), b"abc");
        // The same body under a smaller one is the budget's answer...
        assert!(
            tiny(b"abc", 2)
                .unwrap_err()
                .contains("request media byte budget")
        );
        // ... and a four-byte body is over the same allowance by one.
        assert!(
            tiny(b"abcd", 3)
                .unwrap_err()
                .contains("request media byte budget")
        );
    }

    /// A declared body that stops short is a failed download, not a short one:
    /// half an image must not reach the model as the whole object.
    #[test]
    fn truncated_declared_body_is_refused() {
        let _env = env_guard(&[]);
        let _guard = publish(&["127.0.0.1"], 64);
        // Declares 1 MiB, writes 512 bytes, then hangs up.
        let fixture = Fixture::start(vec![Resp::Truncated {
            declared: 1 << 20,
            head: 512,
        }]);
        let err = download(&fixture.url("/truncated")).err().unwrap();
        assert!(err.contains("media fetch"), "{err}");
        assert!(err.contains("127.0.0.1"), "{err}");
    }

    /// Python checks the declared `Content-Length` *before* decoding, so a
    /// gzipped body whose compressed length is over the cap is refused on the
    /// header — even though its three decoded bytes would have fit. (A client
    /// that decompressed here could not answer this: the length header it
    /// outlives is the one that got dropped.)
    #[test]
    fn gzipped_body_is_refused_on_its_encoded_length() {
        let _env = env_guard(&[]);
        let _guard = publish(&["127.0.0.1"], 64);
        let fixture = Fixture::start(vec![Resp::Gzip {
            plain: b"abc".to_vec(),
        }]);
        let err = media_download(
            &fixture.url("/tiny.gz"),
            &ByteBudget::new(u64::MAX >> 1),
            &MediaPolicy {
                allowed_domains: vec![],
                max_file_size_bytes: 3,
            },
        )
        .err()
        .unwrap();
        assert!(err.contains("exceeds the 3 byte download limit"), "{err}");
    }

    /// ... and the *decoded* stream is capped as it arrives: a small compressed
    /// body that inflates past the limit is refused mid-download, with nothing
    /// in the headers large enough to have given it away (the declared length is
    /// a fraction of the cap).
    #[test]
    fn gzipped_body_is_refused_on_its_decoded_size() {
        let _guard = publish(&["127.0.0.1"], 64);
        let fixture = Fixture::start(vec![Resp::Gzip {
            plain: vec![b'a'; 100_000],
        }]);
        let err = media_download(
            &fixture.url("/bomb.gz"),
            &ByteBudget::new(u64::MAX >> 1),
            &MediaPolicy {
                allowed_domains: vec![],
                max_file_size_bytes: 4096,
            },
        )
        .err()
        .unwrap();
        assert!(
            err.contains("exceeds the 4096 byte download limit"),
            "{err}"
        );
    }

    /// A gzipped body inside the cap arrives inflated, not as the bytes on the
    /// wire — the model is never handed a gzip stream and told it is a JPEG.
    #[test]
    fn gzipped_body_inside_the_cap_arrives_decoded() {
        let _env = env_guard(&[]);
        let _guard = publish(&["127.0.0.1"], 64);
        let fixture = Fixture::start(vec![Resp::Gzip {
            plain: b"remote-media".to_vec(),
        }]);
        assert_eq!(
            download(&fixture.url("/media.gz")).unwrap(),
            b"remote-media"
        );
    }

    /// Redirects are bounded at Python's count: the first request plus
    /// `_MAX_MEDIA_URL_REDIRECTS` hops, then a rejection.
    #[test]
    fn redirect_count_is_bounded() {
        let _env = env_guard(&[]);
        let _guard = publish(&["127.0.0.1"], 64);
        let fixture = Fixture::start(vec![
            Resp::Reply {
                status: 302,
                headers: vec![("Location", "/loop".into())],
                body: vec![],
            };
            10
        ]);
        let err = download(&fixture.url("/loop")).err().unwrap();
        assert!(err.contains("redirects"), "{err}");
        assert_eq!(fixture.connections(), 1 + MAX_MEDIA_URL_REDIRECTS as usize);
    }

    /// A lower configured limit enforces *while streaming*: the body is neither
    /// declared nor complete when the cap fires, and the message names the
    /// configured limit, not the overall budget.
    #[test]
    fn configured_limit_enforces_while_streaming() {
        let _env = env_guard(&[]);
        let _guard = publish(&[], 1);
        let one_mib = 1 << 20;
        // Chunked, no declared length, and one chunk that is nowhere near over:
        // only the bytes that arrived can decide this, mid-download.
        let fixture = Fixture::start(vec![Resp::Streaming {
            declared: 64 << 20,
            bytes: 4 << 20,
        }]);
        let err = download(&fixture.url("/chunked-oversized")).err().unwrap();
        assert!(
            err.contains(&format!("exceeds the {one_mib} byte download limit")),
            "{err}"
        );

        // Declared oversized: refused on the header, before the body arrives
        // (two scripted replies: the same fixture answers the smaller-limit
        // check below too).
        let declared_oversized = || Resp::Reply {
            status: 200,
            headers: vec![("Content-Length", (one_mib * 2).to_string())],
            body: vec![],
        };
        let fixture = Fixture::start(vec![declared_oversized(), declared_oversized()]);
        let err = download(&fixture.url("/oversized")).err().unwrap();
        assert!(
            err.contains(&format!("exceeds the {one_mib} byte download limit")),
            "{err}"
        );
        assert_eq!(fixture.connections(), 1, "no body may be transferred");

        // A limit below the default behaves identically (the default itself is
        // pinned by `policy_defaults_match_python_and_republish_is_a_no_op`;
        // transferring 64 MiB in a unit test is not the point).
        let err = media_download(
            &fixture.url("/oversized"),
            &ByteBudget::new(u64::MAX >> 1),
            &MediaPolicy {
                allowed_domains: vec![],
                max_file_size_bytes: 4096,
            },
        )
        .err()
        .unwrap();
        assert!(
            err.contains("exceeds the 4096 byte download limit"),
            "{err}"
        );
    }

    /// `0` means *no per-file cap*: not the 64 MiB default re-imposed. A body
    /// declared larger than `MAX_FETCH_BYTES` therefore passes the declared-size
    /// check (and here fails later, on the truncated transfer the fixture
    /// performs, never on a download limit).
    #[test]
    fn zero_disables_only_the_per_file_cap() {
        let _env = env_guard(&[]);
        let _guard = publish(&[], 0);
        let fixture = Fixture::start(vec![Resp::Reply {
            status: 200,
            headers: vec![("Content-Length", "2097152".into())],
            body: vec![b'z'; 2 << 20],
        }]);
        assert_eq!(download(&fixture.url("/two-mib")).unwrap().len(), 2 << 20);

        // Declared larger than the 64 MiB default, and the fixture never sends
        // it: the download has to fail on the *truncated transfer*, which is only
        // reachable past the declared-size check. Had `0` been read as a 64 MiB
        // cap, the answer would have been a download limit instead.
        let declared_above_the_default = MAX_FETCH_BYTES + (1 << 20);
        let fixture = Fixture::start(vec![Resp::Reply {
            status: 200,
            headers: vec![("Content-Length", declared_above_the_default.to_string())],
            body: vec![],
        }]);
        let err = media_download(
            &fixture.url("/uncapped"),
            &ByteBudget::new(2 << 20),
            &media_policy(),
        )
        .err()
        .unwrap();
        assert!(err.contains("network read error"), "{err}");
        assert!(!err.contains("download limit"), "{err}");

        // The whole-request allowance still bites, so "no cap" is not "no bound".
        let fixture = Fixture::start(vec![Resp::Streaming {
            declared: 64 << 20,
            bytes: 4 << 20,
        }]);
        let err = media_download(
            &fixture.url("/unlimited"),
            &ByteBudget::new(1 << 20),
            &media_policy(),
        )
        .err()
        .unwrap();
        assert!(err.contains("request media byte budget"), "{err}");
    }

    /// The overall `REQUEST_TIMEOUT` budget is a wall-clock deadline over the
    /// whole download, so a stalled body ends in a timeout — not a hang, and
    /// not with the stalled path in the message.
    #[test]
    fn overall_timeout_bounds_a_stalled_download() {
        let _env = env_guard(&[("REQUEST_TIMEOUT", Some("1"))]);
        let _policy = publish(&[], 64);
        let fixture = Fixture::start(vec![Resp::Streaming {
            declared: 1 << 20,
            bytes: 1024,
        }]);
        let err = download(&fixture.url("/stalled")).err().unwrap();
        assert!(err.to_ascii_lowercase().contains("timed out"), "{err}");
        assert!(!err.contains("stalled"), "{err}");
    }

    /// A transport failure's own text embeds the full URL; the client sees the
    /// origin only.
    #[test]
    fn transport_errors_redact_the_signed_url() {
        let _env = env_guard(&[]);
        let _guard = publish(&[], 64);
        let err = download("http://127.0.0.1:1/signed-path?token=s3cret")
            .err()
            .unwrap();
        assert!(err.contains("media fetch"), "{err}");
        assert!(!err.contains("signed-path"), "{err}");
        assert!(!err.contains("s3cret"), "{err}");
    }

    /// A 404 says so, without echoing the path.
    #[test]
    fn http_error_status_is_reported_without_the_path() {
        let _env = env_guard(&[]);
        let _guard = publish(&[], 64);
        let fixture = Fixture::start(vec![Resp::Reply {
            status: 404,
            headers: vec![],
            body: vec![],
        }]);
        let err = download(&fixture.url("/signed/404?sig=abc")).err().unwrap();
        assert!(err.contains("404"), "{err}");
        assert!(!err.contains("signed"), "{err}");
        assert!(!err.contains("sig=abc"), "{err}");
    }

    /// The Python suite's parser-confusion case: a backslash inside the
    /// authority must not make `evil.example\@safe.example.org` pass for
    /// `safe.example.org` — WHATWG (the parser the client uses, and the one behind
    /// Python's `requests`) ends the authority at the backslash, so the host is
    /// `evil.example`, and it is refused before the connection.
    #[test]
    fn parser_confusion_cannot_bypass_the_allowlist() {
        let _env = env_guard(&[]);
        let _guard = publish(&["safe.example.org"], 64);
        let err = download(r"https://evil.example\@safe.example.org/media")
            .err()
            .unwrap();
        assert!(err.contains("domain is not allowed"), "{err}");
        assert!(err.contains("evil.example"), "{err}");
    }

    /// End-to-end HTTP download against a local one-shot server, and the
    /// default cap's rejection of an oversized response: declared in
    /// `Content-Length` (64 MiB + 2) with only a slice of body actually
    /// written, so the assertion is that the download is refused *before* the
    /// bytes move — which is the whole point of the declared-size check.
    #[test]
    fn http_download_and_cap() {
        let _env = env_guard(&[]);
        let serve = |body: Vec<u8>, content_length: u64| {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let handle = std::thread::spawn(move || {
                use std::io::{BufRead, Write};
                let (stream, _) = listener.accept().unwrap();
                let mut reader = std::io::BufReader::new(stream);
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap() > 2 {
                    line.clear(); // headers until the blank line
                }
                let mut stream = reader.into_inner();
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nConnection: close\r\n\
                     Content-Length: {content_length}\r\n\r\n"
                );
                let _ = stream.write_all(&body);
                std::thread::sleep(std::time::Duration::from_millis(200));
            });
            (addr, handle)
        };

        let _guard = publish(&[], DEFAULT_MEDIA_URL_MAX_FILE_SIZE_MB);
        let (addr, handle) = serve(b"tiny image".to_vec(), 10);
        assert_eq!(
            fetch_bytes(&format!("http://{addr}/img.png")).unwrap(),
            b"tiny image"
        );
        handle.join().unwrap();

        // A response over the cap is rejected without buffering it all.
        let over = MAX_FETCH_BYTES + 2;
        let (addr, handle) = serve(vec![0u8; over as usize], over);
        let err = fetch_bytes(&format!("http://{addr}/big.png"))
            .err()
            .unwrap();
        assert!(err.contains("exceeds"), "{err}");
        drop(handle); // server thread may die on the closed socket; don't join
    }
}
