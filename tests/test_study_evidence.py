import pytest

from benchmarks.study_evidence import clean
from benchmarks.study_report import paired_quality, payback


def test_payback_uses_seconds_not_latency_percentiles():
    assert payback(10, 0.25) == 40
    assert payback(10, 0) is None
    assert payback(10, -0.5) is None
    assert payback(10, None) is None


def test_paired_output_identity_is_not_required_for_valid_pngs():
    def row(hash_value):
        return {
            "success": True,
            "requested_width": 512,
            "requested_height": 512,
            "pixel_sha256": hash_value,
        }

    a = [(None, None, [row("a"), row("b")], None)]
    b = [(None, None, [row("a"), row("c")], None)]
    assert paired_quality(a, b)["by_shape"]["512x512"] == {"paired_valid": 2, "pixel_identical": 1}


def test_export_redacts_identifiers_and_aborts_on_secret_shape():
    assert clean("peer 198.51.100.3; localhost 127.0.0.1; id labpod", ("labpod",)) == (
        "peer [redacted-ip]; localhost 127.0.0.1; id [redacted]"
    )
    with pytest.raises(ValueError, match="Credential-shaped"):
        clean("Authorization: Bearer " + "fictional" * 3, ())
