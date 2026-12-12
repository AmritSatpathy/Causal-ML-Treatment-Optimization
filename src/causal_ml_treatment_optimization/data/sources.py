"""Public release metadata and explicit, byte-bounded acquisition."""

import csv
import json
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from urllib.parse import urlencode
from urllib.request import Request, urlopen

DatasetName = Literal["hillstrom", "criteo"]
SourceScope = Literal["verified_full_release", "release_preview", "unverified_local_file"]

_HILLSTROM_FILENAME = "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
_CRITEO_REVISION = "2424920019e49d52d72c13ac1143ec5d53af276b"
_CRITEO_RELEASE_ROWS = 13_979_592
_CRITEO_VIEWER = "https://datasets-server.huggingface.co/rows?" + urlencode({
    "dataset": "criteo/criteo-uplift", "config": "default", "split": "train",
})
_CRITEO_PAGE_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class DatasetRelease:
    name: DatasetName
    release: str
    urls: tuple[str, ...]
    description_url: str
    sha256: str
    terms: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    outcomes: tuple[str, ...]
    assignment: str
    exposure: str | None = None
    nominal_assignment_probability: float | None = None

    @property
    def features(self) -> tuple[str, ...]:
        return self.numeric + self.categorical

    @property
    def columns(self) -> tuple[str, ...]:
        exposure = (self.exposure,) if self.exposure is not None else ()
        return self.features + (self.assignment,) + self.outcomes + exposure


RELEASES: dict[DatasetName, DatasetRelease] = {
    "hillstrom": DatasetRelease(
        name="hillstrom",
        release="MineThatData 2008-03-20",
        urls=(
            f"http://www.minethatdata.com/{_HILLSTROM_FILENAME}",
            f"https://raw.githubusercontent.com/W-Tran/uplift-modelling/master/data/hillstrom/{_HILLSTROM_FILENAME}",
        ),
        description_url="https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html",
        sha256="0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece",
        terms="Original challenge made the data available for analysis. Explicit redistribution terms unavailable.",
        numeric=("recency", "history", "mens", "womens", "newbie"),
        categorical=("history_segment", "zip_code", "channel"),
        outcomes=("visit", "conversion", "spend"),
        assignment="segment",
        nominal_assignment_probability=0.5,
    ),
    "criteo": DatasetRelease(
        name="criteo",
        release=f"Criteo Uplift v2.1 (Hugging Face {_CRITEO_REVISION})",
        urls=(
            f"https://huggingface.co/datasets/criteo/criteo-uplift/resolve/{_CRITEO_REVISION}/"
            "criteo-research-uplift-v2.1.csv.gz",
        ),
        description_url="https://ailab.criteo.com/criteo-uplift-prediction-dataset/",
        sha256="2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc",
        terms="CC BY-NC-SA 4.0",
        numeric=tuple(f"f{i}" for i in range(12)),
        categorical=(),
        outcomes=("visit", "conversion"),
        assignment="treatment",
        exposure="exposure",
    ),
}


@dataclass(frozen=True, slots=True)
class DatasetFile:
    path: Path
    dataset: DatasetName
    scope: SourceScope
    sha256: str
    retrieval_url: str | None = None
    viewer_windows: tuple[tuple[int, int], ...] = ()


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate_header(header: list[str], release: DatasetRelease) -> None:
    if len(header) != len(set(header)) or any(not name.strip() for name in header):
        raise ValueError("CSV header contains duplicate or empty column names")
    missing = sorted(set(release.columns).difference(header))
    if missing:
        raise ValueError(f"{release.name} CSV is missing required columns: {', '.join(missing)}")


def _fetch_hillstrom(release: DatasetRelease, timeout: float) -> tuple[bytes, str]:
    errors = []
    for url in release.urls:
        try:
            request = Request(url, headers={"Accept-Encoding": "identity"})
            with urlopen(request, timeout=timeout) as response:
                body = response.read(4_200_001)
            if sha256(body).hexdigest() == release.sha256:
                return body, url
            errors.append(f"{url}: SHA-256 mismatch")
        except (OSError, ValueError) as exc:
            errors.append(f"{url}: {exc}")
    raise OSError("Could not acquire the pinned Hillstrom file. " + " | ".join(errors))


def _criteo_windows(rows: int) -> tuple[tuple[int, int], ...]:
    # Center small windows in evenly spaced sections across the viewer order.
    # The source is ordered, so an initial prefix can omit an assignment arm.
    pages = max(min(rows, 4), (rows + 99) // 100)
    base, remainder = divmod(rows, pages)
    windows = []
    for page in range(pages):
        length = base + int(page < remainder)
        center = (2 * page + 1) * _CRITEO_RELEASE_ROWS // (2 * pages)
        windows.append((center - length // 2, length))
    return tuple(windows)


def _fetch_criteo_preview(
    release: DatasetRelease, windows: tuple[tuple[int, int], ...], timeout: float,
) -> bytes:
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=release.columns, lineterminator="\n")
    writer.writeheader()
    expected_columns = set(release.columns)
    for offset, length in windows:
        url = f"{_CRITEO_VIEWER}&offset={offset}&length={length}"
        request = Request(url, headers={"Accept-Encoding": "identity"})
        with urlopen(request, timeout=timeout) as response:
            if response.headers.get("X-Revision") != _CRITEO_REVISION:
                raise ValueError("Criteo viewer response does not match the pinned release revision")
            body = response.read(_CRITEO_PAGE_BYTES + 1)
        if len(body) > _CRITEO_PAGE_BYTES:
            raise ValueError("Criteo viewer response exceeded the page byte limit")
        page = json.loads(body)
        if (
            not isinstance(page, dict) or page.get("num_rows_total") != _CRITEO_RELEASE_ROWS
            or page.get("partial") is not False
        ):
            raise ValueError("Criteo viewer returned an incomplete or different release")
        records = page.get("rows")
        if not isinstance(records, list) or len(records) != length:
            raise ValueError("Criteo viewer returned unexpected row indices")
        for index, record in enumerate(records, start=offset):
            if not isinstance(record, dict) or record.get("row_idx") != index:
                raise ValueError("Criteo viewer returned unexpected row indices")
            row = record.get("row")
            if record.get("truncated_cells") or not isinstance(row, dict) or set(row) != expected_columns:
                raise ValueError("Criteo viewer returned truncated rows or unexpected columns")
            writer.writerow(row)
    return output.getvalue().encode("utf-8")


def fetch_dataset(
    name: DatasetName, directory: Path, *, preview_rows: int = 1_000, timeout: float = 30.0
) -> DatasetFile:
    """Acquire Hillstrom or a revision-checked Criteo preview and fingerprint the bytes."""
    release = RELEASES[name]
    windows: tuple[tuple[int, int], ...] = ()
    if name == "hillstrom":
        destination = directory / "hillstrom-2008.csv"
        if destination.is_file() and sha256_file(destination) == release.sha256:
            return DatasetFile(destination, name, "verified_full_release", release.sha256)
        body, url = _fetch_hillstrom(release, timeout)
        scope: SourceScope = "verified_full_release"
    else:
        if type(preview_rows) is not int or not 1 <= preview_rows <= 2_000:
            raise ValueError("preview_rows must be an integer in [1, 2_000]")
        destination = directory / f"criteo-v2.1-preview-{preview_rows}.csv"
        url = _CRITEO_VIEWER
        windows = _criteo_windows(preview_rows)
        body = _fetch_criteo_preview(release, windows, timeout)
        scope = "release_preview"
    header = next(csv.reader([body.split(b"\n", 1)[0].decode("utf-8-sig")]))
    validate_header(header, release)
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(body)
            output.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return DatasetFile(destination, name, scope, sha256(body).hexdigest(), url, windows)
