//! Resolve I/O-backed media sources on the API runtime, before MM dispatch.
//!
//! The MM worker pool is fixed, core-pinned CPU capacity: a slow image host — or
//! a file on a hanging network mount — must never occupy it, and a request's
//! images must download concurrently, not in `n * REQUEST_TIMEOUT`. URLs and
//! file paths resolve here through `sglang-mm`'s `fetch_bytes_budgeted` (one
//! owner for proxy/timeout/cap semantics, and the one enforcer of the launch
//! media-URL policy: allowlist, per-file cap, redirect validation — see
//! `sglang_mm::common::fetch` and `ServerArgs::configure_media_url_policy`) and
//! ride out-of-band as [`crate::message::request::MmData::prefetched`], which
//! [`crate::multi_modality::payload::to_mm_input`] swaps back in.
//!
//! Two entry points, one implementation:
//! * [`prefetch_all`] — the whole `/generate` batch, as today;
//! * [`prefetch`] — one [`MmData`], for the OpenAI Chat / Responses and Anthropic
//!   Messages paths, whose adapters build `MmData` themselves and hand it over
//!   before dispatch (the policy is process state, so no `AppState` parameter is
//!   needed to call either one).

use std::sync::Arc;

use bytes::Bytes;
use sglang_mm::common::fetch::{ByteBudget, fetch_bytes_budgeted};
use sglang_mm::driver::{MAX_ITEMS_PER_REQUEST, MAX_REQUEST_BYTES};
use tokio::sync::Semaphore;

use crate::message::request::{GenerateRequest, MmData};
use crate::multi_modality::payload::{io_sources, item_count};

/// Global bound on concurrent media fetches across all in-flight requests;
/// excess acquisitions queue on the semaphore without holding a thread.
static PERMITS: Semaphore = Semaphore::const_new(32);

/// Fill [`MmData::prefetched`] for every request, all fetches across the batch
/// concurrent. Any failure rejects the call (a 400, as on the Python path).
///
/// The driver's budgets ([`MAX_ITEMS_PER_REQUEST`], [`MAX_REQUEST_BYTES`]) are
/// enforced *here* rather than in `sglang_mm::driver::process`, where 64 sources
/// of 64 MiB would already be resident. The driver keeps its own checks as the
/// backstop for callers without a prefetch layer.
pub async fn prefetch_all(requests: &mut [GenerateRequest]) -> Result<(), String> {
    // Preflight the *whole* batch first: planning is where the item budget
    // rejects, and an out-of-budget later member must 400 before an earlier
    // member has a download under way — polling a per-request `prefetch` join
    // directly starts the earlier fetches on first poll, whatever the later
    // members plan to say.
    let mut plans = Vec::with_capacity(requests.len());
    for req in requests.iter() {
        plans.push(plan_sources(req.mm.as_deref())?);
    }
    // Then every source of the batch fetches concurrently (globally bounded
    // inside `fetch_ordered`), one whole-request allowance per member, and any
    // failure still rejects the whole call — a 400, as on the Python path.
    let fetched = futures::future::try_join_all(
        plans
            .into_iter()
            .map(|sources| fetch_ordered(sources, MAX_REQUEST_BYTES)),
    )
    .await?;
    // An empty result is "nothing to fetch": `prefetched` stays untouched.
    for (req, bytes) in requests.iter_mut().zip(fetched) {
        if !bytes.is_empty() {
            req.mm
                .as_deref_mut()
                .expect("sources came from mm")
                .prefetched = bytes;
        }
    }
    Ok(())
}

/// Resolve one request's I/O-backed sources (URLs, `file://`, absolute paths)
/// into [`MmData::prefetched`], concurrently, under the process media policy.
///
/// `Ok(())` covers a payload with no I/O-backed source (nothing to fetch,
/// `prefetched` untouched); an `Err` is the whole request's rejection text — the
/// same string a batched [`prefetch_all`] answers with, so an endpoint cannot
/// drift from `/generate` on what a bad source means. Item order is
/// [`crate::multi_modality::payload::io_sources`] order, which is what
/// `to_mm_input` consumes.
pub async fn prefetch(mm: &mut MmData) -> Result<(), String> {
    let sources = plan_sources(Some(mm))?;
    if sources.is_empty() {
        return Ok(());
    }
    mm.prefetched = fetch_ordered(sources, MAX_REQUEST_BYTES).await?;
    Ok(())
}

/// The item budget rejects before a single byte is fetched, so one oversized
/// request cannot occupy the fetch pool at all.
fn plan_sources(mm: Option<&MmData>) -> Result<Vec<String>, String> {
    let Some(image_data) = mm.and_then(|m| m.image_data.as_ref()) else {
        return Ok(Vec::new());
    };
    if item_count(image_data) > MAX_ITEMS_PER_REQUEST {
        return Err(format!(
            "multimodal request exceeds {MAX_ITEMS_PER_REQUEST} media items"
        ));
    }
    Ok(io_sources(image_data))
}

/// Resolve one request's sources concurrently (globally bounded), in order,
/// against one shared whole-request allowance
/// ([`MAX_REQUEST_BYTES`], the driver's own bound — the per-file cap is the
/// launch policy's). Overflow rejects mid-download and `try_join_all` drops the
/// rest, so queued sources never start.
async fn fetch_ordered(sources: Vec<String>, total_bytes: u64) -> Result<Vec<Bytes>, String> {
    let budget = Arc::new(ByteBudget::new(total_bytes));
    futures::future::try_join_all(sources.into_iter().map(|src| {
        let budget = Arc::clone(&budget);
        async move {
            // The permit is acquired here, on the API worker (queueing costs a
            // future, not a thread), and then handed over *with* the download:
            // a cancelled caller leaves it owned by the running blocking task,
            // so it is held for exactly the blocking I/O and released by it —
            // never leaked by a future that stopped awaiting it, and never
            // dropped early by one that was dropped mid-read.
            let _permit = PERMITS.acquire().await.expect("semaphore never closed");
            // Blocking I/O: parks a lazily-spawned blocking-pool thread, never
            // an API worker. Those threads are pinned round-robin over the api
            // core set (see `on_thread_start` in `runtime::start`) — off the
            // CPU-bound stages, and mostly I/O-parked, so sharing is fine.
            tokio::task::spawn_blocking(move || {
                // The permit's owner is now the task: its lifetime is exactly
                // the blocking read, and the release happens on that task's
                // completion. A cancelled caller detaches the task, not the
                // permit — so a disconnect at worst holds a slot for the rest
                // of one (bounded) download instead of dropping the permit
                // while a thread is still reading the response.
                let _permit = _permit;
                fetch_bytes_budgeted(&src, &budget)
            })
            .await
            .map_err(|e| format!("media prefetch: {e}"))?
            .map(Bytes::from)
        }
    }))
    .await
}

#[cfg(test)]
mod tests {
    use rmpv::Value;

    use super::*;

    fn serve(bodies: Vec<Vec<u8>>) -> std::net::SocketAddr {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for body in bodies {
                use std::io::{BufRead, Write};
                let (stream, _) = listener.accept().unwrap();
                let mut reader = std::io::BufReader::new(stream);
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap() > 2 {
                    line.clear(); // headers until the blank line
                }
                let mut stream = reader.into_inner();
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(&body).unwrap();
            }
        });
        addr
    }

    fn mm_request(image_data: Value) -> GenerateRequest {
        GenerateRequest {
            mm: Some(Box::new(MmData {
                image_data: Some(image_data),
                ..Default::default()
            })),
            ..Default::default()
        }
    }

    /// URLs and file paths resolve concurrently into `prefetched` in source
    /// order; CPU-only sources and mm-free requests are untouched.
    #[tokio::test]
    async fn resolves_io_sources() {
        let addr = serve(vec![b"one".to_vec(), b"two".to_vec()]);
        let path = std::env::temp_dir().join(format!("sglang-prefetch-{}", std::process::id()));
        std::fs::write(&path, b"zzz").unwrap();
        let mut requests = vec![
            mm_request(Value::Array(vec![
                Value::from(format!("http://{addr}/a.png")),
                Value::from("data:image/png;base64,x"),
                Value::from(format!("http://{addr}/b.png")),
                Value::from(path.display().to_string()),
            ])),
            GenerateRequest::default(),
        ];
        prefetch_all(&mut requests).await.unwrap();
        std::fs::remove_file(&path).ok();
        let fetched = &requests[0].mm.as_ref().unwrap().prefetched;
        // The one-shot server answers in accept order, so contents may swap
        // between the two URLs; all three bodies must arrive.
        let mut got: Vec<&[u8]> = fetched.iter().map(|b| b.as_ref()).collect();
        got.sort();
        assert_eq!(got, vec![b"one".as_ref(), b"two".as_ref(), b"zzz".as_ref()]);
        assert!(requests[1].mm.is_none());
    }

    /// The item budget is per request, and the whole batch rejects before a
    /// single fetch starts — even when an earlier, valid member would have
    /// fetched happily first (the pre-batch refactor planned the whole batch up
    /// front; this is the behaviour the per-request path must keep). Proven
    /// deterministically with a dedicated current-thread runtime: a fetch is
    /// the only thing here that starts a blocking-pool worker (the counted
    /// callback runs on blocking-pool threads; `block_on` drives from the
    /// caller's thread), and dropping the runtime runs every detached worker to
    /// completion before the count is read — zero workers, zero fetch attempts.
    #[test]
    fn item_budget_is_per_request_in_a_batch() {
        let workers = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = Arc::clone(&workers);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .on_thread_start(move || {
                counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            })
            .build()
            .unwrap();
        // The good source points at the closed loopback port 1: were it ever
        // fetched, the call would fail as a transport error, not as the item
        // budget — and the worker that ran it would still be counted.
        let good = mm_request(Value::from("http://127.0.0.1:1/a.png"));
        let too_many = mm_request(Value::Array(
            (0..=MAX_ITEMS_PER_REQUEST)
                .map(|i| format!("/definitely/not/here-{i}.png").into())
                .collect(),
        ));
        let mut requests = vec![good, too_many];
        let err = rt.block_on(prefetch_all(&mut requests)).err().unwrap();
        assert_eq!(
            err,
            format!("multimodal request exceeds {MAX_ITEMS_PER_REQUEST} media items")
        );
        assert!(
            requests[1].mm.as_ref().unwrap().prefetched.is_empty(),
            "{err}"
        );
        assert!(
            requests[0].mm.as_ref().unwrap().prefetched.is_empty(),
            "{err}"
        );
        drop(rt);
        assert_eq!(
            workers.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "an over-budget later member must 400 before the earlier member fetches"
        );
    }

    #[tokio::test]
    async fn failed_download_rejects() {
        let mut requests = vec![mm_request(Value::from("http://127.0.0.1:1/nope.png"))];
        let err = prefetch_all(&mut requests).await.err().unwrap();
        assert!(err.contains("media fetch"), "{err}");
    }

    /// The item budget rejects before any source is touched: all of these would
    /// fail to fetch, so a fetch error would prove fetching started.
    #[tokio::test]
    async fn item_budget_rejects_before_fetching() {
        let sources: Vec<Value> = (0..=MAX_ITEMS_PER_REQUEST)
            .map(|i| Value::from(format!("/definitely/not/here-{i}.png")))
            .collect();
        let mut requests = vec![mm_request(Value::Array(sources))];
        let err = prefetch_all(&mut requests).await.err().unwrap();
        assert_eq!(
            err,
            format!("multimodal request exceeds {MAX_ITEMS_PER_REQUEST} media items")
        );
        assert!(requests[0].mm.as_ref().unwrap().prefetched.is_empty());
    }

    /// The single-`MmData` entry point (the Chat / Responses / Messages path):
    /// the same resolution, the same out-of-band ordering, the same errors — and
    /// a payload with no I/O-backed source is accepted untouched.
    #[tokio::test]
    async fn prefetch_fills_one_mm_data() {
        let addr = serve(vec![b"first".to_vec(), b"second".to_vec()]);
        let mut mm = MmData {
            image_data: Some(Value::Array(vec![
                Value::from(format!("http://{addr}/1.png")),
                Value::from(format!("http://{addr}/2.png")),
            ])),
            ..Default::default()
        };
        prefetch(&mut mm).await.unwrap();
        let mut got: Vec<&[u8]> = mm.prefetched.iter().map(|b| b.as_ref()).collect();
        got.sort();
        assert_eq!(got, vec![b"first".as_ref(), b"second".as_ref()]);

        let mut cpu_only = MmData {
            image_data: Some(Value::from("data:image/png;base64,x")),
            ..Default::default()
        };
        prefetch(&mut cpu_only).await.unwrap();
        assert!(cpu_only.prefetched.is_empty());

        // The item budget speaks before any fetch, exactly as in a batch.
        let too_many = MmData {
            image_data: Some(Value::Array(
                (0..=MAX_ITEMS_PER_REQUEST)
                    .map(|i| format!("/definitely/not/here-{i}.png").into())
                    .collect(),
            )),
            ..Default::default()
        };
        let batch_err = prefetch_all(&mut [mm_request(too_many.image_data.clone().unwrap())])
            .await
            .err()
            .unwrap();
        let mut one = too_many;
        assert_eq!(prefetch(&mut one).await.err().unwrap(), batch_err);
    }

    /// Dropping a prefetch mid-download (a client disconnect, a shutdown) must
    /// neither strand the global fetch permit nor hang the caller: the permit
    /// rides with the blocking task, so the cancelled fetch releases it when its
    /// own I/O ends and the next prefetch runs on schedule.
    #[tokio::test]
    async fn cancelled_prefetch_does_not_wedge_the_pool() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            use std::io::{BufRead, Write};
            while let Ok((stream, _)) = listener.accept() {
                let mut reader = std::io::BufReader::new(stream);
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 2 {
                    line.clear();
                }
                let mut stream = reader.into_inner();
                // Starts a 100 KiB body, then stops talking: every fetch to this
                // host is a blocking read until its own deadline.
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\nb").unwrap();
                std::thread::sleep(std::time::Duration::from_millis(400));
            }
        });
        let url = format!("http://{addr}/slow.png");
        let mut mm = MmData {
            image_data: Some(Value::from(url.clone())),
            ..Default::default()
        };
        let cancelled = prefetch(&mut mm);
        tokio::time::timeout(std::time::Duration::from_millis(30), cancelled)
            .await
            .expect_err("the stalled body must still be blocking");
        drop(mm);

        // A second prefetch through the same (bounded, shared) pool still
        // starts, and completes — as an error, when its deadline runs out —
        // rather than queueing behind a permit the cancelled fetch kept.
        let mut again = MmData {
            image_data: Some(Value::from(url)),
            ..Default::default()
        };
        let err = tokio::time::timeout(std::time::Duration::from_secs(30), prefetch(&mut again))
            .await
            .expect("a cancelled fetch must not wedge the permit pool")
            .expect_err("the stalled body still never arrives");
        assert!(err.contains("media fetch"), "{err}");
    }

    /// Sources legal alone but collectively over the limit are rejected while
    /// downloading, not once every body is resident.
    #[tokio::test]
    async fn byte_budget_is_shared_across_sources() {
        let addr = serve(vec![vec![b'a'; 4096], vec![b'b'; 4096]]);
        let sources = vec![
            format!("http://{addr}/a.png"),
            format!("http://{addr}/b.png"),
        ];
        // Room for one body, not both.
        let err = fetch_ordered(sources, 6144).await.err().unwrap();
        assert!(err.contains("request media byte budget"), "{err}");
    }

    /// ...and a fitting set still fetches: the budget never over-rejects.
    #[tokio::test]
    async fn byte_budget_admits_a_fitting_request() {
        let addr = serve(vec![vec![b'a'; 4096], vec![b'b'; 4096]]);
        let sources = vec![
            format!("http://{addr}/a.png"),
            format!("http://{addr}/b.png"),
        ];
        let fetched = fetch_ordered(sources, MAX_REQUEST_BYTES).await.unwrap();
        assert_eq!(fetched.iter().map(|b| b.len()).sum::<usize>(), 8192);
    }
}
