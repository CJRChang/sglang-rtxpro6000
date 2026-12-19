"""The media-URL policy handoff to the embedded Rust server.

``SGLANG_RUST_SERVER`` moves remote media downloads from the Python
(``sglang.srt.utils.common.download_remote_media``) path to the Rust one
(``sglang_mm::common::fetch``), so the two servers must enforce one policy. The
policy is two ``server_args`` fields — ``--allowed-media-domains`` and
``--media-url-max-file-size-mb`` — and the only thing that can drift in transit
is the typed launch handoff (``RustServer._build_server_args`` → the extension's
``ServerArgs``, whose constructor takes every field as a required keyword, so a
Rust field without its Python side fails at boot). What is checked here:

* the *resolved* allowlist — what ``configure_media_url_security`` returned
  during resolution, not the raw argument — and the configured cap arrive;
* reading them back off the extension's ``ServerArgs`` returns exactly what
  Python decided, so the Rust boot check and Rust-side re-normalization cannot
  disagree with it;
* an unset policy carries Python's own defaults, and ``0`` stays ``0`` (it means
  "no per-file cap"; a default substituted on the way over would re-impose one).

The behavior behind the values (allowlist matched on the initial URL and every
redirect before I/O, the cap enforced while streaming, the overall request
budget kept with the cap off, no signed URL in a public error) is pinned against
a local HTTP fixture in ``rust/sglang-mm/src/common/fetch.rs``; the Python side
of the same rules is ``test/registered/unit/multimodal/test_media_url_security.py``.

Usage:
python3 -m unittest test_rust_server_media_policy
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.common import configure_media_url_security
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_rust_server_built

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _scheduler(server_args):
    """Just the surface ``_build_server_args`` reads: the record, a resolved
    model config, one DP rank, and a KV capacity. Booting a real scheduler to
    hand over two fields would need a GPU."""
    return SimpleNamespace(
        server_args=server_args,
        model_config=SimpleNamespace(
            context_len=2048,
            vocab_size=1024,
            is_multimodal=False,
            get_default_sampling_params=lambda: {},
        ),
        ps=SimpleNamespace(attn_dp_rank=0, dp_size=1),
        max_total_num_tokens=1024,
    )


@unittest.skipUnless(
    is_rust_server_built(), "embedded rust server extension not built"
)
class TestRustServerMediaPolicy(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # `never`: a test must not start a cargo build of the frontend.
        from sglang.srt.rust_extensions import load_rust_extension

        cls.ext = load_rust_extension(
            "sglang.srt.rust_extensions._server", mode="never"
        )

    def tearDown(self):
        # Resolution publishes the media policy into process globals; leave the
        # next test's process state alone.
        configure_media_url_security([], max_file_size_mb=64)

    def _build(self, **media_fields):
        # served_model_name / tokenizer_path explicit: the Rust field types are
        # `str`, so a record's `None` defaults would fail the handoff for a
        # reason this test is not about.
        server_args = ServerArgs(
            model_path="dummy",
            served_model_name="dummy",
            tokenizer_path="dummy",
            **media_fields,
        )
        # Parsing leaves the record raw; the normalized allowlist is a
        # declaration, so resolve the way a launcher does.
        server_args.resolve_once()
        from sglang.srt.managers.rust_server import RustServer

        with (
            mock.patch("sglang.srt.managers.rust_server.get_serving") as serving,
            mock.patch(
                "sglang.srt.managers.rust_server.get_observability"
            ) as observability,
            mock.patch(
                "sglang.srt.managers.rust_server.compute_num_reserved_tokens",
                return_value=0,
            ),
        ):
            serving.return_value.host = "127.0.0.1"
            observability.return_value.log_level = "info"
            return RustServer._build_server_args(_scheduler(server_args))

    def test_resolved_policy_reaches_the_rust_server(self):
        built = self._build(
            allowed_media_domains=[" CDN.example.com ", "127.0.0.1"],
            media_url_max_file_size_mb=7,
        )
        self.assertEqual(built.allowed_media_domains, ["127.0.0.1", "cdn.example.com"])
        self.assertEqual(built.media_url_max_file_size_mb, 7)

    def test_unset_policy_and_cap_off_carry_python_values(self):
        built = self._build()
        # Unset: any domain, and the 64 MiB default — the answer the Python path
        # configures for the same record.
        self.assertEqual(built.allowed_media_domains, [])
        self.assertEqual(built.media_url_max_file_size_mb, 64)
        # `0` is carried as `0`: no per-file cap, not a substituted default.
        self.assertEqual(
            self._build(media_url_max_file_size_mb=0).media_url_max_file_size_mb, 0
        )


if __name__ == "__main__":
    unittest.main()
