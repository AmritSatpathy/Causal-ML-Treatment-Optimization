import json
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from causal_ml_treatment_optimization.data import sources
from causal_ml_treatment_optimization.data.real import load_dataset


class Response(BytesIO):
    def __init__(self, body: bytes, revision: str = "") -> None:
        super().__init__(body)
        self.headers = {"X-Revision": revision}


def test_hillstrom_download_verifies_bytes_and_reuses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = sources.RELEASES["hillstrom"]
    body = (",".join(release.columns) + "\n").encode()
    digest = sha256(body).hexdigest()
    monkeypatch.setitem(sources.RELEASES, "hillstrom", replace(release, sha256=digest))
    calls = []

    def open_fake(request, *, timeout):
        calls.append(request.full_url)
        return Response(body if len(calls) > 1 else b"corrupt")

    monkeypatch.setattr(sources, "urlopen", open_fake)
    fetched = sources.fetch_dataset("hillstrom", tmp_path)
    repeat = sources.fetch_dataset("hillstrom", tmp_path)
    assert fetched.path.read_bytes() == body
    assert fetched.sha256 == repeat.sha256 == digest
    assert fetched.scope == repeat.scope == "verified_full_release"
    assert fetched.retrieval_url == release.urls[1]
    assert tuple(calls) == release.urls


def test_failed_hillstrom_fetch_does_not_publish_bad_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sources, "urlopen", lambda *args, **kwargs: Response(b"corrupt"))
    with pytest.raises(OSError, match="SHA-256 mismatch"):
        sources.fetch_dataset("hillstrom", tmp_path)
    assert not list(tmp_path.iterdir())


def viewer_response(offset: int, length: int, defect: str = "") -> Response:
    row = {name: 0 for name in sources.RELEASES["criteo"].columns}
    records = [
        {"row_idx": i, "truncated_cells": [], "row": {**row, "treatment": i % 2}}
        for i in range(offset, offset + length)
    ]
    if defect == "columns":
        records[0]["row"]["post_treatment"] = 1
    if defect == "indices":
        records[0]["row_idx"] -= 1
    if defect == "truncated":
        records[0]["truncated_cells"] = ["f0"]
    payload = {"rows": records, "num_rows_total": 13_979_592, "partial": defect == "partial"}
    revision = "wrong" if defect == "revision" else "2424920019e49d52d72c13ac1143ec5d53af276b"
    return Response(json.dumps(payload).encode(), revision)


def test_criteo_acquisition_ingestion_and_artifact_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []

    def open_fake(request, *, timeout):
        args = parse_qs(urlsplit(request.full_url).query)
        assert args["dataset"] == ["criteo/criteo-uplift"]
        offset, length = int(args["offset"][0]), int(args["length"][0])
        requests.append((offset, length))
        return viewer_response(offset, length)

    monkeypatch.setattr(sources, "urlopen", open_fake)
    file = sources.fetch_dataset("criteo", tmp_path, preview_rows=350)
    assert file.scope == "release_preview"
    assert len(requests) == 4
    assert tuple(requests) == file.viewer_windows
    assert all(0 < length <= 100 for _, length in requests)
    assert sum(length for _, length in requests) == 350
    assert requests[-1][0] - requests[0][0] > 10_000_000

    sample = load_dataset("criteo", file, max_rows=75, chunk_size=11)
    assert len(sample.observed.features) == 75
    assert sample.provenance.scanned_rows == 350
    assert sample.provenance.viewer_windows == file.viewer_windows
    assert sample.provenance.file_sha256 == file.sha256
    assert sample.provenance.source_scope == "release_preview"
    assert sample.provenance.published_release_sha256 != file.sha256
    assert sample.observed.randomized_propensity is None
    converted = load_dataset("criteo", file.path)
    assert converted.provenance.source_scope == "unverified_local_file"
    with file.path.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        load_dataset("criteo", file)


@pytest.mark.parametrize(("defect", "message"), [
    ("revision", "pinned release revision"),
    ("partial", "incomplete or different release"),
    ("indices", "unexpected row indices"),
    ("columns", "unexpected columns"),
    ("truncated", "truncated rows"),
])
def test_criteo_rejects_unverified_viewer_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str, message: str,
) -> None:
    def open_fake(request, *, timeout):
        args = parse_qs(urlsplit(request.full_url).query)
        return viewer_response(int(args["offset"][0]), int(args["length"][0]), defect)

    monkeypatch.setattr(sources, "urlopen", open_fake)
    with pytest.raises(ValueError, match=message):
        sources.fetch_dataset("criteo", tmp_path, preview_rows=5)
    assert not list(tmp_path.iterdir())


def test_criteo_rejects_unbounded_preview_request(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="preview_rows"):
        sources.fetch_dataset("criteo", tmp_path, preview_rows=10_000)


def test_criteo_caps_each_response_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    limit = 256 * 1024
    requested = []

    class OversizedResponse(Response):
        def read(self, size: int = -1) -> bytes:
            requested.append(size)
            return super().read(size)

    response = OversizedResponse(b"x" * (limit + 10), "2424920019e49d52d72c13ac1143ec5d53af276b")
    monkeypatch.setattr(sources, "urlopen", lambda *args, **kwargs: response)
    with pytest.raises(ValueError, match="page byte limit"):
        sources.fetch_dataset("criteo", tmp_path, preview_rows=10)
    assert requested == [limit + 1]
    assert not list(tmp_path.iterdir())
