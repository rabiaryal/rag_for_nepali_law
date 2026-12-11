"""Download Nepal law PDFs from the Nepal Law Commission website.

Flow (discovered from the live site):

1. ``/pages/alphabetical-index-of-acts/`` renders one table of every Act:
   ``[serial, act name, volume]`` where the name links to ``/category/<id>/``.
2. Each ``/category/<id>/`` page links the Act's PDF(s).

Respects robots.txt and rate-limits requests (one request per ``--delay`` seconds).
Stores source URL, law name, year and language in ``data/raw/manifest.json``.

Usage:
    python scripts/download_docs.py --limit 10 --delay 2.0
    python scripts/download_docs.py --match श्रम --delay 2.0
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
import urllib.robotparser
from dataclasses import asdict, dataclass
from urllib.parse import urlparse

import httpx

from nepal_law_rag.config import PROJECT_ROOT

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("download_docs")

RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"
USER_AGENT = "nepal-law-rag/0.1 (portfolio research project; contact via GitHub)"
BASE_URL = "https://lawcommission.gov.np"
INDEX_URL = f"{BASE_URL}/pages/alphabetical-index-of-acts/"
REQUEST_DELAY_S = 2.0

_NE_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Curated catalogue: Nepali law names + the keywords used to match the site's
# index table (which is Nepali-only). ``language`` records the source language
# of the PDF we expect; loaders.detect_language() re-checks after parsing.
#
# NOTE: procurement/tender/bidding laws are deliberately excluded.
# NOTE: only laws actually hosted on lawcommission.gov.np are listed. The
# National Labour Relations Act, Apprenticeship Act and Occupational Safety
# Act are not published there (checked alphabetical index + all category
# tables), so they are out of corpus. Entries with ``category_url`` skip the
# alphabetical index (Constitution, Muluki codes, Electronic Transactions Act
# are not indexed as rows there) and resolve the PDF directly from that
# category's table rows.
LAW_CATALOGUE: list[dict[str, object]] = [
    {
        "doc_id": "constitution_2015_ne",
        "law_name": "नेपालको संविधान २०७२",
        "law_name_en": "Constitution of Nepal 2015",
        "year": 2015,
        "language": "ne",
        "keywords": ["संविधान"],
        "category_url": "https://lawcommission.gov.np/category/1807/",
    },
    {
        "doc_id": "labour_act_2074_ne",
        "law_name": "श्रम ऐन २०७४",
        "law_name_en": "Labour Act 2074 (2017)",
        "year": 2017,
        "language": "ne",
        "keywords": ["श्रम ऐन"],
    },
    {
        "doc_id": "consumer_protection_act_2075_ne",
        "law_name": "उपभोक्ता संरक्षण ऐन २०७५",
        "law_name_en": "Consumer Protection Act 2075 (2018)",
        "year": 2018,
        "language": "ne",
        "keywords": ["उपभोक्ता संरक्षण"],
    },
    {
        "doc_id": "muluki_civil_code_2074_ne",
        "law_name": "मुलुकी देवानी संहिता २०७४",
        "law_name_en": "Muluki Civil Code (Muluki Ain) 2074",
        "year": 2017,
        "language": "ne",
        "keywords": ["मुलुकी देवानी संहिता"],
        "category_url": "https://lawcommission.gov.np/category/2166/",
    },
    {
        "doc_id": "muluki_criminal_code_2074_ne",
        "law_name": "मुलुकी अपराध संहिता २०७४",
        "law_name_en": "Muluki Criminal Code 2074",
        "year": 2017,
        "language": "ne",
        "keywords": ["मुलुकी अपराध संहिता"],
        "category_url": "https://lawcommission.gov.np/category/2166/",
    },
    {
        "doc_id": "right_to_information_act_2064_ne",
        "law_name": "सूचनाको हकसम्बन्धी ऐन २०६४",
        "law_name_en": "Right to Information Act 2064 (2007)",
        "year": 2007,
        "language": "ne",
        "keywords": ["सूचनाको हक"],
    },
    {
        "doc_id": "electronic_transactions_act_2063_ne",
        "law_name": "इलेक्ट्रोनिक लेनदेन ऐन २०६३",
        "law_name_en": "Electronic Transactions Act 2063 (2006)",
        "year": 2006,
        "language": "ne",
        "keywords": ["विद्युतीय", "इलेक्ट्रोनिक"],
        "category_url": "https://lawcommission.gov.np/category/1784/",
    },
]


@dataclass
class DownloadRecord:
    """Manifest entry for one downloaded file."""

    doc_id: str
    law_name: str
    law_name_en: str
    year: int
    language: str
    source_url: str
    file_path: str
    bytes: int
    downloaded_at: str
    fetched_via: str = "direct"


@dataclass
class IndexEntry:
    """One row of the site's alphabetical index of Acts."""

    title: str
    category_url: str


def _robots_allowed(client: httpx.Client, url: str) -> bool:
    """Check robots.txt for the target host (fail open only on network errors)."""
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    parser = urllib.robotparser.RobotFileParser()
    try:
        resp = client.get(robots_url, timeout=10.0)
        if resp.status_code >= 400:
            return True  # no robots.txt -> allowed
        parser.parse(resp.text.splitlines())
    except Exception as exc:
        logger.warning("robots.txt check failed (%s); allowing", exc)
        return True
    return bool(parser.can_fetch(USER_AGENT, url))


def fetch_act_index(client: httpx.Client) -> list[IndexEntry]:
    """Parse the alphabetical index table into (title, category_url) entries."""
    resp = client.get(INDEX_URL)
    resp.raise_for_status()
    entries: list[IndexEntry] = []
    for row in re.findall(r"<tr.*?</tr>", resp.text, re.S):
        cells = [
            re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<t[dh].*?</t[dh]>", row, re.S)
        ]
        hrefs = re.findall(r'href="([^"]*/category/\d+/[^"]*)"', row)
        if len(cells) < 2 or not hrefs:
            continue
        title = cells[1].strip()
        if not title or title == "ऐनको नाम":
            continue
        entries.append(IndexEntry(title=title, category_url=hrefs[0]))
    logger.info("Act index contains %d entries", len(entries))
    return entries


def _normalize(text: str) -> str:
    """Lowercase + strip punctuation for tolerant keyword matching."""
    return re.sub(r"[\s,।\-–—()]+", "", text).lower()


def match_entry(entries: list[IndexEntry], keywords: list[str]) -> IndexEntry | None:
    """Find the index row whose title contains every keyword (normalized)."""
    matches = match_entries(entries, keywords)
    return matches[0] if matches else None


def match_entries(entries: list[IndexEntry], keywords: list[str]) -> list[IndexEntry]:
    """All index rows whose title contains every keyword (normalized)."""
    normalized_keywords = [_normalize(k) for k in keywords if _normalize(k)]
    if not normalized_keywords:
        return []  # empty keywords would vacuously match every row
    return [
        entry for entry in entries if all(k in _normalize(entry.title) for k in normalized_keywords)
    ]


def _category_page_count(html: str) -> int:
    """Max page number advertised by ``?page=N`` links on a category page."""
    pages = [int(n) for n in re.findall(r"[?&]page=(\d+)", html)]
    return max(pages, default=1)


def _iter_rows(html: str) -> list[tuple[str, str | None]]:
    """Extract ``(row title, pdf href)`` pairs from a category page table."""
    rows: list[tuple[str, str | None]] = []
    for row in re.findall(r"<tr.*?</tr>", html, re.S):
        cells = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip()
            for c in re.findall(r"<t[dh].*?</t[dh]>", row, re.S)
        ]
        if len(cells) < 2:
            continue
        hrefs = [h for h in re.findall(r'href="([^"]+)"', row) if ".pdf" in h.lower()]
        rows.append((cells[1], hrefs[0] if hrefs else None))
    return rows


def resolve_pdf(
    client: httpx.Client,
    category_url: str,
    title: str,
    keywords: list[str],
    delay: float = REQUEST_DELAY_S,
) -> str | None:
    """Find the PDF row for ``title`` across a paginated category page.

    Category pages group many Acts; each table row is
    ``[serial, Act title, date, PDF link]`` and pages via ``?page=N``.
    A row matches when its normalized title equals the index title or
    contains every keyword. Never guesses: returns ``None`` if no row fits.
    """
    first = client.get(category_url)
    first.raise_for_status()
    html_pages = {1: first.text}
    for page_no in range(2, _category_page_count(first.text) + 1):
        time.sleep(delay)
        sep = "&" if "?" in category_url else "?"
        resp = client.get(f"{category_url}{sep}page={page_no}")
        resp.raise_for_status()
        html_pages[page_no] = resp.text

    normalized_title = _normalize(title)
    normalized_keywords = [_normalize(k) for k in keywords if _normalize(k)]
    for page_no in sorted(html_pages):
        for row_title, pdf in _iter_rows(html_pages[page_no]):
            if not pdf:
                continue
            haystack = _normalize(row_title)
            title_hit = bool(normalized_title) and haystack == normalized_title
            keyword_hit = bool(normalized_keywords) and all(
                k in haystack for k in normalized_keywords
            )
            if title_hit or keyword_hit:
                return pdf
    return None


def _is_complete_pdf(content: bytes) -> bool:
    """A usable PDF starts with the magic and ends with an EOF marker.

    The Wayback Machine occasionally serves captures truncated mid-stream
    (often at exactly 1 MiB), so status 200 is not enough.
    """
    return content[:5] == b"%PDF-" and b"%%EOF" in content[-2048:]


def _wayback_snapshots(client: httpx.Client, pdf_url: str) -> list[str]:
    """Wayback timestamps for ``pdf_url``, largest capture first."""
    resp = client.get(
        "https://web.archive.org/cdx/search/cdx",
        params={"url": pdf_url, "output": "json", "filter": "statuscode:200"},
        timeout=60.0,
    )
    resp.raise_for_status()
    rows = json.loads(resp.text)
    if len(rows) < 2:
        return []
    header, *data = rows
    ts_idx = header.index("timestamp")
    len_idx = header.index("length")
    return [r[ts_idx] for r in sorted(data, key=lambda r: -int(r[len_idx]))]


def _fetch_pdf(
    client: httpx.Client,
    pdf_url: str,
    delay: float = REQUEST_DELAY_S,
) -> tuple[bytes, str] | None:
    """Download a PDF directly (retries), falling back to the Wayback Machine.

    The Law Commission CDN (giwmscdnone.gov.np) drops TLS connections before
    sending headers for large files on some networks, so the archived copy is
    tried as a fallback. Every candidate is checked for truncation; the Wayback
    CDX index is consulted for alternative captures if the newest is cut off.
    Returns ``(bytes, source)`` or ``None``.
    """
    browser_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
        ),
        "Referer": f"{BASE_URL}/",
    }
    for _attempt in range(2):
        try:
            resp = client.get(pdf_url, headers=browser_headers)
            if resp.status_code < 400 and _is_complete_pdf(resp.content):
                return resp.content, "direct"
            logger.warning("Direct fetch returned status %s for %s", resp.status_code, pdf_url)
        except Exception as exc:
            logger.warning("Direct fetch failed (%s) for %s", exc, pdf_url)
        time.sleep(delay)

    wayback_url = f"https://web.archive.org/web/0id_/{pdf_url}"
    logger.info("Falling back to Wayback Machine: %s", wayback_url)
    try:
        resp = client.get(wayback_url, headers=browser_headers, timeout=120.0)
        if resp.status_code < 400 and _is_complete_pdf(resp.content):
            return resp.content, "wayback"
        logger.warning(
            "Wayback capture unusable (status %s, %d bytes) for %s",
            resp.status_code,
            len(resp.content),
            pdf_url,
        )
    except Exception as exc:
        logger.warning("Wayback fallback failed (%s) for %s", exc, pdf_url)

    # Newest capture may be truncated; try the largest archived captures.
    try:
        snapshots = _wayback_snapshots(client, pdf_url)
    except Exception as exc:
        logger.error("CDX lookup failed (%s) for %s", exc, pdf_url)
        return None
    for ts in snapshots:
        time.sleep(delay)
        try:
            resp = client.get(
                f"https://web.archive.org/web/{ts}id_/{pdf_url}",
                headers=browser_headers,
                timeout=180.0,
            )
            if resp.status_code < 400 and _is_complete_pdf(resp.content):
                return resp.content, "wayback"
            logger.warning(
                "Snapshot %s unusable (status %s, %d bytes)",
                ts,
                resp.status_code,
                len(resp.content),
            )
        except Exception as exc:
            logger.warning("Snapshot %s failed (%s)", ts, exc)
    logger.error("No complete PDF found for %s", pdf_url)
    return None


def load_manifest() -> dict[str, DownloadRecord]:
    if not MANIFEST_PATH.exists():
        return {}
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {item["doc_id"]: DownloadRecord(**item) for item in raw}


def save_manifest(records: dict[str, DownloadRecord]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(r) for r in records.values()]
    MANIFEST_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def download(
    limit: int | None = None,
    delay: float = REQUEST_DELAY_S,
    match: str | None = None,
) -> list[DownloadRecord]:
    """Download catalogue entries that are not already in the manifest."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()

    catalogue = LAW_CATALOGUE[:limit] if limit else LAW_CATALOGUE
    if match:
        needle = _normalize(match)
        catalogue = [e for e in catalogue if needle in _normalize(str(e["law_name"]))]

    with httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=60.0,
        follow_redirects=True,
    ) as client:
        if not _robots_allowed(client, INDEX_URL):
            logger.error("robots.txt disallows %s; aborting", INDEX_URL)
            return list(manifest.values())

        entries = fetch_act_index(client)
        time.sleep(delay)

        for item in catalogue:
            doc_id = str(item["doc_id"])
            if doc_id in manifest:
                logger.info("Skipping %s (already downloaded)", doc_id)
                continue

            keywords = [str(k) for k in item["keywords"]]
            override = item.get("category_url")
            if override:
                candidates = [IndexEntry(title=str(item["law_name"]), category_url=str(override))]
            else:
                candidates = match_entries(entries, keywords)
            if not candidates:
                logger.warning("No index match for %s (keywords: %s)", doc_id, ", ".join(keywords))
                continue

            pdf_url = None
            for candidate in candidates:
                logger.info("Matched %s -> %s", doc_id, candidate.title)
                time.sleep(delay)
                try:
                    pdf_url = resolve_pdf(
                        client, candidate.category_url, candidate.title, keywords, delay
                    )
                except Exception as exc:
                    logger.error("Failed to resolve PDF for %s: %s", doc_id, exc)
                if pdf_url:
                    break
            if not pdf_url:
                logger.warning(
                    "No PDF row for %s among %d category page(s)",
                    doc_id,
                    len(candidates),
                )
                continue
            time.sleep(delay)

            logger.info("Downloading %s -> %s", doc_id, pdf_url)
            fetched = _fetch_pdf(client, pdf_url, delay)
            if fetched is None:
                logger.error("Could not download %s", doc_id)
                continue
            content, fetched_via = fetched

            file_path = RAW_DIR / f"{doc_id}.pdf"
            file_path.write_bytes(content)
            manifest[doc_id] = DownloadRecord(
                doc_id=doc_id,
                law_name=str(item["law_name"]),
                law_name_en=str(item["law_name_en"]),
                year=int(item["year"]),
                language=str(item["language"]),
                source_url=pdf_url,
                file_path=file_path.relative_to(PROJECT_ROOT).as_posix(),
                bytes=len(content),
                downloaded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                fetched_via=fetched_via,
            )
            save_manifest(manifest)
            time.sleep(delay)  # rate limit: one request per `delay` seconds

    logger.info("Downloaded %d documents total", len(manifest))
    return list(manifest.values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Max number of catalogue entries")
    parser.add_argument(
        "--delay", type=float, default=REQUEST_DELAY_S, help="Seconds between requests"
    )
    parser.add_argument(
        "--match", type=str, default=None, help="Only laws whose name contains this text"
    )
    args = parser.parse_args()
    download(limit=args.limit, delay=args.delay, match=args.match)


if __name__ == "__main__":
    main()
