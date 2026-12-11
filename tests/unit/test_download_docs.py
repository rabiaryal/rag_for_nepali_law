"""Unit tests for the pure logic in scripts/download_docs.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "download_docs.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location("npl_download_docs", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["npl_download_docs"] = module
    spec.loader.exec_module(module)
    return module


docs = _load_module()


class _FakeResponse:
    """Minimal stand-in for httpx.Response used by the downloader."""

    def __init__(self, status_code: int = 200, text: str = "", content: bytes = b"") -> None:
        self.status_code = status_code
        self.text = text
        self.content = content or text.encode()

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeClient:
    """httpx.Client double serving canned category-page HTML."""

    def __init__(self, pages: dict[int, str], cdx: list[list[str]] | None = None) -> None:
        self._pages = pages
        self._cdx = cdx or []
        self.requested: list[str] = []

    def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        self.requested.append(url)
        if "cdx/search/cdx" in url:
            import json

            return _FakeResponse(200, text=json.dumps(self._cdx))
        page = 1
        if "page=" in url:
            page = int(url.rsplit("page=", 1)[1])
        if page not in self._pages:
            return _FakeResponse(404, text="")
        return _FakeResponse(200, text=self._pages[page])


# --------------------------------------------------------------------------- #
# match_entries
# --------------------------------------------------------------------------- #


def _entry(title: str) -> Any:
    return docs.IndexEntry(title=title, category_url="http://site/category/1/")


def test_match_entries_requires_every_keyword() -> None:
    entries = [
        _entry("विद्युतीय (इलेक्ट्रोनिक) कारोबार ऐन, २०६३"),
        _entry("विद्युतीय केबल ऐन, २०६०"),
    ]
    out = docs.match_entries(entries, ["विद्युतीय", "इलेक्ट्रोनिक"])
    assert [e.title for e in out] == ["विद्युतीय (इलेक्ट्रोनिक) कारोबार ऐन, २०६३"]


def test_match_entries_ignores_punctuation_and_whitespace() -> None:
    out = docs.match_entries([_entry("श्रम  ऐन, २०७४")], ["श्रम ऐन"])
    assert len(out) == 1


def test_match_entries_no_match_returns_empty() -> None:
    assert docs.match_entries([_entry("अन्य ऐन")], ["गायब शब्द"]) == []


def test_match_entries_empty_keywords_returns_empty() -> None:
    # `all([])` is True, but empty keyword lists are meaningless -> no match.
    assert docs.match_entries([_entry("श्रम ऐन")], []) == []


# --------------------------------------------------------------------------- #
# _category_page_count / _iter_rows
# --------------------------------------------------------------------------- #


def test_category_page_count_reads_max_page_link() -> None:
    html = '<a href="/category/1/?page=2">2</a> <a href="/category/1/?page=3">3</a>'
    assert docs._category_page_count(html) == 3


def test_category_page_count_defaults_to_one() -> None:
    assert docs._category_page_count("<table><tr><td>x</td></tr></table>") == 1


def test_iter_rows_pairs_title_with_pdf_href() -> None:
    html = (
        "<table>"
        "<tr><td>१</td><td>श्रम ऐन, २०७४</td><td>2074</td>"
        '<td><a href="/files/labour.pdf">पिडिएफ</a></td></tr>'
        "<tr><td>२</td><td>केही ऐन</td><td>2070</td><td>कुनै लिङ्क छैन</td></tr>"
        "</table>"
    )
    rows = docs._iter_rows(html)
    assert rows[0] == ("श्रम ऐन, २०७४", "/files/labour.pdf")
    assert rows[1] == ("केही ऐन", None)


def test_iter_rows_skips_header_row_without_cells() -> None:
    assert docs._iter_rows("<table><tr><th>कुनै तालिका छैन</th></tr></table>") == []


# --------------------------------------------------------------------------- #
# resolve_pdf (client injected -> no network)
# --------------------------------------------------------------------------- #


def _category_html(rows: str, pages: int = 1) -> str:
    links = "".join(f'<a href="?page={n}">{n}</a>' for n in range(2, pages + 1))
    return f"<html>{links}<table>{rows}</table></html>"


def test_resolve_pdf_finds_row_by_title() -> None:
    rows = (
        "<tr><td>१</td><td>श्रम ऐन, २०७४</td><td>2074-08</td>"
        '<td><a href="/files/labour.pdf">PDF</a></td></tr>'
    )
    client = _FakeClient({1: _category_html(rows)})
    assert docs.resolve_pdf(client, "http://site/category/1/", "श्रम ऐन २०७४", ["श्रम ऐन"]) == (
        "/files/labour.pdf"
    )


def test_resolve_pdf_paginates_until_match() -> None:
    page1 = _category_html(
        '<tr><td>१</td><td>अर्को ऐन</td><td>2070</td><td><a href="/a.pdf">x</a></td></tr>',
        pages=2,
    )
    page2 = _category_html(
        "<tr><td>१</td><td>सूचनाको हकसम्बन्धी ऐन, २०६४</td><td>2064</td>"
        '<td><a href="/rti.pdf">x</a></td></tr>'
    )
    client = _FakeClient({1: page1, 2: page2})
    pdf = docs.resolve_pdf(client, "http://site/category/1/", "सूचनाको हक ऐन", ["सूचनाको हक"])
    assert pdf == "/rti.pdf"
    assert any("page=2" in u for u in client.requested)


def test_resolve_pdf_returns_none_when_no_row_fits() -> None:
    rows = "<tr><td>१</td><td>गायब ऐन</td><td>2070</td><td><a href='/x.pdf'>x</a></td></tr>"
    client = _FakeClient({1: _category_html(rows)})
    assert docs.resolve_pdf(client, "http://site/category/1/", "मेल नखाने शीर्षक", ["कुनैपनि"]) is None


# --------------------------------------------------------------------------- #
# _is_complete_pdf
# --------------------------------------------------------------------------- #


def test_is_complete_pdf_accepts_valid_tail() -> None:
    assert docs._is_complete_pdf(b"%PDF-1.4\nbody...\n%%EOF\n")


def test_is_complete_pdf_rejects_truncated_payload() -> None:
    # Wayback occasionally serves captures cut off at exactly 1 MiB.
    assert not docs._is_complete_pdf(b"%PDF-1.4\n" + b"\x00" * 100)


def test_is_complete_pdf_rejects_non_pdf() -> None:
    assert not docs._is_complete_pdf(b"<html>rate limited</html>%%EOF")


# --------------------------------------------------------------------------- #
# _wayback_snapshots
# --------------------------------------------------------------------------- #


def test_wayback_snapshots_sorted_largest_first() -> None:
    cdx = [
        ["urlkey", "timestamp", "original", "mimetype", "statuscode", "digest", "length"],
        ["a", "20240101000000", "u", "application/pdf", "200", "d", "1000"],
        ["a", "20250812144059", "u", "application/pdf", "200", "d", "999999"],
        ["a", "20230101000000", "u", "application/pdf", "200", "d", "500"],
    ]
    client = _FakeClient({}, cdx=cdx)
    assert docs._wayback_snapshots(client, "http://x/y.pdf") == [
        "20250812144059",
        "20240101000000",
        "20230101000000",
    ]


def test_wayback_snapshots_empty_when_no_captures() -> None:
    client = _FakeClient({}, cdx=[["urlkey", "timestamp", "length"]])
    assert docs._wayback_snapshots(client, "http://x/y.pdf") == []
