//! The scheduler wire structs — the Rust mirror of the Python `io_struct`
//! messages this server sends (`python/sglang/srt/managers/io_struct.py`).
//! Each is a msgspec `array_like=True` struct, so **field order is wire order**
//! and `rmp_serde`'s default struct-as-array encoding reproduces it.

use bytes::Bytes;
use serde::Serialize;

use super::request::GenerateRequest;
use super::sampling::SamplingParams;
use super::types::TokenIds;
use super::types::{Tagged, control_messages, wire_struct};
use crate::utils::error::Error;

wire_struct! {
    /// The scheduler's `TokenizedGenerateReqInput`. Keep in lockstep with the
    /// Python declaration: inserting a field anywhere but the end shifts every
    /// later field on the wire.
    pub(super) TokenizedGenerateReqInput<'a> {
        input_text: Option<&'a str>,
        /// Always nil: the ids ride the ring's columnar buffer, not msgpack.
        input_ids: (),
        input_embeds: (),
        mm_inputs: (),
        token_type_ids: (),
        sampling_params: &'a SamplingParams,
        return_logprob: bool,
        logprob_start_len: i64,
        top_logprobs_num: i64,
        token_ids_logprob: Option<&'a TokenIds>,
        stream: bool,
        /// Not exposed by this server yet; the scheduler needs the slot filled.
        return_sampling_mask: bool,
        return_flat_raw_top_logprobs: bool,
        return_hidden_states: bool,
        /// Filler block (not exposed by this server yet): default/nil slots so
        /// the PD fields below land on their Python wire indices (25–31).
        return_routed_experts: bool,
        routed_experts_start_len: i64,
        return_indexer_topk: bool,
        session_id: (),
        session_params: (),
        lora_id: (),
        custom_logit_processor: (),
        positional_embed_overrides: (),
        /// PD-disaggregation block.
        bootstrap_host: Option<&'a str>,
        bootstrap_port: Option<i64>,
        bootstrap_room: Option<i64>,
        bootstrap_pair_key: Option<&'a str>,
        decode_tp_size: Option<i64>,
        routed_dp_rank: Option<i64>,
        disagg_prefill_dp_rank: Option<i64>,
        /// The scheduler's routing key slot, which this server leaves unset.
        routing_key: (),
        require_reasoning: bool,
        /// Python decodes by position. Emit the intervening fields with their
        /// defaults so `extra_key` and `cache_salt` land at indices 35 and 44.
        priority: (),
        /// Caller-defined cache namespace; see [`GenerateRequest::extra_key`].
        extra_key: Option<&'a str>,
        no_logs: bool,
        return_bytes: bool,
        return_entropy: bool,
        need_wait_for_mm_inputs: (),
        num_items_assigned: (),
        encoder_urls: (),
        multi_item_delimiter_indices: (),
        time_stats: (),
        /// Per-tenant radix-tree salt; see [`GenerateRequest::cache_salt`].
        cache_salt: Option<&'a str>,
    }
}

// Owned-rid messages: these are held by a [`ControlRequest`] inside an owned
// `Request`, so they cannot borrow the rid that request owns. `pub(crate)`
// because that enum is crate-visible — their fields stay private, so only the
// constructors below can build one.
control_messages! {
    /// The scheduler's `AbortReq`: stop generating for one rid.
    AbortReq {
        /// This server never aborts the whole queue — only the one rid.
        abort_all: bool,
        finished_reason: (),
        abort_message: (),
    }

    /// `/server_info`'s control request: a bare `BaseReq` with no extra fields.
    GetInternalStateReq {}
}

/// Borrow a request as its wire struct, resolving `Option` scalars to the wire
/// defaults Python's own fields carry. Borrowed, not owned: every field is a
/// reference into `req`, so an owning `From` would return references to a
/// dropped local.
///
/// The rid comes from [`GenerateRequest::rid`] — the same value `submit` copied
/// into the owning `Request`, so the scheduler, the detok registration and
/// `meta_info.id` cannot disagree.
impl<'a> From<&'a GenerateRequest> for TokenizedGenerateReqInput<'a> {
    fn from(req: &'a GenerateRequest) -> Self {
        Self {
            rid: &req.rid,
            input_text: req.text.as_deref(),
            input_ids: (),
            input_embeds: (),
            mm_inputs: (),
            token_type_ids: (),
            sampling_params: &req.sampling_params,
            return_logprob: req.return_logprob,
            logprob_start_len: req.logprob_start_len,
            top_logprobs_num: req.top_logprobs_num,
            token_ids_logprob: req.token_ids_logprob.as_ref(),
            stream: req.stream,
            return_sampling_mask: req.return_sampling_mask,
            return_flat_raw_top_logprobs: false,
            return_hidden_states: req.return_hidden_states,
            return_routed_experts: false,
            routed_experts_start_len: 0,
            return_indexer_topk: false,
            session_id: (),
            session_params: (),
            lora_id: (),
            custom_logit_processor: (),
            positional_embed_overrides: (),
            bootstrap_host: req.bootstrap_host.as_deref(),
            bootstrap_port: req.bootstrap_port,
            bootstrap_room: req.bootstrap_room,
            bootstrap_pair_key: req.bootstrap_pair_key.as_deref(),
            decode_tp_size: req.decode_tp_size,
            routed_dp_rank: req.routed_dp_rank,
            disagg_prefill_dp_rank: req.disagg_prefill_dp_rank,
            routing_key: (),
            require_reasoning: req.require_reasoning,
            priority: (),
            extra_key: req.extra_key.as_deref(),
            no_logs: false,
            return_bytes: false,
            return_entropy: false,
            need_wait_for_mm_inputs: (),
            num_items_assigned: (),
            encoder_urls: (),
            multi_item_delimiter_indices: (),
            time_stats: (),
            cache_salt: req.cache_salt.as_deref(),
        }
    }
}

impl GetInternalStateReq {
    pub fn new(rid: String) -> Self {
        Self { rid }
    }
}

impl AbortReq {
    pub fn new(rid: String, abort_all: bool) -> Self {
        Self {
            rid,
            abort_all,
            finished_reason: (),
            abort_message: (),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abort_req_msgpack_shape() {
        let b = AbortReq::new("12345".into(), false).encode().unwrap();
        let val = rmpv::decode::read_value(&mut &b[..]).unwrap();
        let arr = val.as_array().expect("array");
        assert_eq!(
            arr.len(),
            6,
            "AbortReq = [tag, rid, http_ipc, abort_all, finished_reason, abort_message]"
        );
        assert_eq!(arr[0].as_str(), Some("AbortReq"));
        assert_eq!(arr[1].as_str(), Some("12345"));
        assert!(arr[2].is_nil());
        assert_eq!(arr[3].as_bool(), Some(false));
        assert!(arr[4].is_nil());
        assert!(arr[5].is_nil());
    }

    /// The header must be positionally aligned: `input_embeds` (idx 5) /
    /// `token_type_ids` (idx 7) present as nil so `sampling_params` lands at idx 8 and
    /// the array reaches msgspec's min length. Regression guard for that decode failure.
    #[test]
    fn to_header_msgpack_is_positionally_aligned() {
        let req = GenerateRequest {
            rid: "r1".into(),
            text: Some("hi".into()),
            input_ids: Some(vec![1, 2, 3]),
            sampling_params: SamplingParams {
                max_new_tokens: Some(5),
                ..Default::default()
            },
            return_logprob: true,
            logprob_start_len: -1,
            top_logprobs_num: 3,
            return_hidden_states: true,
            stream: true,
            ..Default::default()
        };
        let bytes = TokenizedGenerateReqInput::from(&req).encode().unwrap();
        let val = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        let arr = val.as_array().expect("array");
        // msgspec requires >= 14 (through `stream`); we emit through `cache_salt`,
        // the last field Python declares, because the two cache namespaces below
        // sit at fixed positions in a POSITIONAL array.
        assert_eq!(arr.len(), 45, "header ends at cache_salt");
        assert_eq!(arr[0].as_str(), Some("TokenizedGenerateReqInput"));
        assert_eq!(arr[1].as_str(), Some("r1"));
        assert!(arr[5].is_nil(), "idx 5 must be input_embeds (nil)");
        assert!(arr[7].is_nil(), "idx 7 must be token_type_ids (nil)");
        // An ARRAY, not a map: Python's `SamplingParams` is
        // `msgspec.Struct(array_like=True)`, so it decodes positionally.
        assert!(arr[8].is_array(), "sampling_params must land at idx 8");
        assert_eq!(arr[9].as_bool(), Some(true), "return_logprob at idx 9");
        assert_eq!(arr[11].as_u64(), Some(3), "top_logprobs_num at idx 11");
        assert_eq!(arr[13].as_bool(), Some(true), "stream at idx 13");
        // idx 14 is `return_sampling_mask` (never client-set); a shift here would
        // silently flip the wrong scheduler field.
        assert_eq!(
            arr[14].as_bool(),
            Some(false),
            "return_sampling_mask at idx 14"
        );
        assert_eq!(
            arr[15].as_bool(),
            Some(false),
            "return_flat_raw_top_logprobs at idx 15"
        );
        assert_eq!(
            arr[16].as_bool(),
            Some(true),
            "return_hidden_states at idx 16"
        );
    }

    /// The PD block must land on Python's wire indices 25–31, with the filler
    /// block (17–24) holding its defaults — a shift here silently routes KV
    /// transfers to the wrong host/room.
    #[test]
    fn header_bootstrap_block_is_positionally_aligned() {
        let req = GenerateRequest {
            rid: "r1".into(),
            text: Some("hi".into()),
            bootstrap_host: Some("10.0.0.1".into()),
            bootstrap_port: Some(8998),
            bootstrap_room: Some(i64::MAX), // routers draw from [0, 2^63)
            bootstrap_pair_key: Some("pk".into()),
            decode_tp_size: Some(2),
            routed_dp_rank: Some(3),
            disagg_prefill_dp_rank: Some(4),
            ..Default::default()
        };
        let bytes = TokenizedGenerateReqInput::from(&req).encode().unwrap();
        let val = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
        let arr = val.as_array().expect("array");
        assert_eq!(arr[17].as_bool(), Some(false), "return_routed_experts");
        assert_eq!(arr[18].as_u64(), Some(0), "routed_experts_start_len");
        assert_eq!(arr[19].as_bool(), Some(false), "return_indexer_topk");
        for (i, slot) in arr.iter().enumerate().take(25).skip(20) {
            assert!(slot.is_nil(), "idx {i} must be a nil default");
        }
        assert_eq!(arr[25].as_str(), Some("10.0.0.1"), "bootstrap_host at 25");
        assert_eq!(arr[26].as_u64(), Some(8998), "bootstrap_port at 26");
        assert_eq!(arr[27].as_i64(), Some(i64::MAX), "bootstrap_room at 27");
        assert_eq!(arr[28].as_str(), Some("pk"), "bootstrap_pair_key at 28");
        assert_eq!(arr[29].as_i64(), Some(2), "decode_tp_size at 29");
        assert_eq!(arr[30].as_i64(), Some(3), "routed_dp_rank at 30");
        assert_eq!(arr[31].as_i64(), Some(4), "disagg_prefill_dp_rank at 31");
        assert!(arr[32].is_nil(), "routing_key at 32");
        assert_eq!(arr[33].as_bool(), Some(false), "require_reasoning at 33");
    }

    /// The two cache namespaces must land on Python's wire indices 35 and 44,
    /// each in its OWN slot, with the unported block around them holding its
    /// msgspec default. A shift here costs a tenant its isolation without saying
    /// so: the scheduler reads a namespace out of the wrong slot (or none at all)
    /// and reuses another request's prefix. The receiver pins the same two
    /// indices — `test_io_struct.py::TestTokenizedReqInputMsgpack::
    /// test_cache_namespace_wire_indices`.
    #[test]
    fn header_cache_namespace_block_is_positionally_aligned() {
        let encode = |extra_key: Option<&str>, cache_salt: Option<&str>| {
            let req = GenerateRequest {
                rid: "r1".into(),
                text: Some("hi".into()),
                extra_key: extra_key.map(str::to_owned),
                cache_salt: cache_salt.map(str::to_owned),
                ..Default::default()
            };
            let bytes = TokenizedGenerateReqInput::from(&req).encode().unwrap();
            rmpv::decode::read_value(&mut &bytes[..]).unwrap()
        };

        let both = encode(Some("tenant-A"), Some("salt-B"))
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(both.len(), 45, "header ends at cache_salt");
        assert!(both[34].is_nil(), "priority at 34");
        assert_eq!(
            both[35].as_str(),
            Some("tenant-A"),
            "extra_key at 35, not concatenated into anything"
        );
        for (idx, name) in [
            (36, "no_logs"),
            (37, "return_bytes"),
            (38, "return_entropy"),
        ] {
            // msgspec takes a real `bool` here, so nil would be a type error.
            assert_eq!(both[idx].as_bool(), Some(false), "{name} at {idx}");
        }
        for slot in &both[39..44] {
            // `need_wait_for_mm_inputs` … `time_stats`: all Optional, so nil is
            // their default.
            assert!(slot.is_nil(), "unported defaulted slot");
        }
        assert_eq!(both[44].as_str(), Some("salt-B"), "cache_salt at 44");

        // Each field is independent: one set, the other absent (the omitted case
        // costs two nils and nothing else), and the pre-existing 3.3.0 header for
        // the same request still decodes with both unset.
        for (name, arr, extra_key, cache_salt) in [
            (
                "extra_key only",
                encode(Some("tenant-A"), None),
                Some("tenant-A"),
                None,
            ),
            (
                "cache_salt only",
                encode(None, Some("salt-B")),
                None,
                Some("salt-B"),
            ),
            ("both omitted", encode(None, None), None, None),
        ] {
            let arr = arr.as_array().unwrap().clone();
            assert_eq!(arr[35].as_str(), extra_key, "{name}");
            assert_eq!(arr[44].as_str(), cache_salt, "{name}");
        }
    }
}
