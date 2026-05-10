from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

BASE_URL = "https://www.shl.com"
CATALOG_URL = f"{BASE_URL}/products/product-catalog/"
OUTPUT_PATH = Path("data/catalog.json")
REQUEST_DELAY_SECONDS = 1.0

TEST_TYPE_CODES = {
    "ability": "A",
    "abilities": "A",
    "biodata": "B",
    "competency": "C",
    "competencies": "C",
    "development": "D",
    "assessment exercise": "E",
    "knowledge": "K",
    "skills": "K",
    "motivational": "M",
    "motivation": "M",
    "personality": "P",
    "situational judgement": "S",
    "situational judgment": "S",
}


@dataclass(frozen=True)
class ProductLink:
    name: str
    url: str


def _text(node) -> str:
    if node is None:
        return ""
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def _parse_bool(value: str | None) -> bool | None:
    if not value:
        return None
    normalized = value.strip().lower()
    if normalized in {"yes", "y", "true", "available", "✓", "✔"}:
        return True
    if normalized in {"no", "n", "false", "not available", "x", "✗"}:
        return False
    return None


def _parse_duration(text: str) -> int | None:
    match = re.search(r"(\d{1,3})\s*(?:minutes?|mins?)", text, flags=re.I)
    if match:
        return int(match.group(1))
    return None


def _extract_test_type(text: str) -> str | None:
    explicit = re.search(r"Test Type:\s*([ABCDEKMPS](?:\s+[ABCDEKMPS])*)", text)
    if explicit:
        return explicit.group(1).split()[0]
    lowered = text.lower()
    for label, code in TEST_TYPE_CODES.items():
        if label in lowered:
            return code
    code_match = re.search(r"\b([ABCDEKMPS])\b", text)
    return code_match.group(1) if code_match else None


def _split_list(value: str | None) -> list[str] | None:
    if not value:
        return None
    parts = re.split(r",|;|\||\n|/|\band\b", value, flags=re.I)
    cleaned = [part.strip(" -") for part in parts if part.strip(" -")]
    return cleaned or None


def _absolute_url(url: str) -> str:
    return urljoin(BASE_URL, url)


async def _allowed_by_robots(client: httpx.AsyncClient, url: str) -> bool:
    robots_url = urljoin(BASE_URL, "/robots.txt")
    parser = RobotFileParser()
    try:
        response = await client.get(robots_url, timeout=20)
        response.raise_for_status()
    except httpx.HTTPError:
        logging.warning("Could not fetch robots.txt; refusing to scrape.")
        return False
    parser.parse(response.text.splitlines())
    return parser.can_fetch("*", url)


async def _get(client: httpx.AsyncClient, url: str) -> httpx.Response:
    await asyncio.sleep(REQUEST_DELAY_SECONDS)
    response = await client.get(url, timeout=30, follow_redirects=True)
    response.raise_for_status()
    return response


def _catalog_urls(first_html: str) -> list[str]:
    soup = BeautifulSoup(first_html, "lxml")
    urls = {f"{CATALOG_URL}?start=0&type=1"}
    for anchor in soup.select("a[href]"):
        href = anchor.get("href", "")
        if "product-catalog" not in href:
            continue
        full = _absolute_url(href)
        parsed = urlparse(full)
        query = parse_qs(parsed.query)
        if "1" in query.get("type", []):
            urls.add(full)
    for start in range(0, 421, 12):
        urls.add(f"{CATALOG_URL}?start={start}&type=1")
    return sorted(urls)


def _extract_links(html: str) -> list[ProductLink]:
    soup = BeautifulSoup(html, "lxml")
    links: list[ProductLink] = []
    individual_section_at = html.lower().find("individual test solutions")
    if individual_section_at < 0:
        return []
    for anchor in soup.select("a[href]"):
        href = anchor.get("href", "")
        text = _text(anchor)
        if not text or "product-catalog" not in href:
            continue
        href_at = html.find(href)
        if individual_section_at >= 0 and href_at >= 0 and href_at < individual_section_at:
            continue
        parsed = urlparse(_absolute_url(href))
        if "/view/" not in parsed.path:
            continue
        if any(skip in text.lower() for skip in ["learn more", "product catalog", "pre-packaged job"]):
            continue
        full_url = _absolute_url(href).split("#")[0]
        if full_url.rstrip("/") == CATALOG_URL.rstrip("/"):
            continue
        links.append(ProductLink(name=text, url=full_url))
    deduped = {}
    for link in links:
        deduped[link.url] = link
    return list(deduped.values())


def _field_from_labels(soup: BeautifulSoup, labels: list[str]) -> str | None:
    label_pattern = re.compile("|".join(re.escape(label) for label in labels), re.I)
    for node in soup.find_all(string=label_pattern):
        parent = node.parent
        if parent is None:
            continue
        row_text = _text(parent.parent if parent.parent else parent)
        value = label_pattern.sub("", row_text, count=1).strip(" :")
        if value and len(value) < 500:
            return value
    return None


def _description(soup: BeautifulSoup) -> str | None:
    main = soup.select_one("main") or soup.select_one("article") or soup.body
    if main is None:
        return None
    for selector in ["nav", "footer", "header", "script", "style", "form"]:
        for node in main.select(selector):
            node.decompose()
    text = _text(main)
    return text or None


async def _scrape_product(client: httpx.AsyncClient, link: ProductLink) -> dict:
    response = await _get(client, link.url)
    if "/product-catalog/view/" not in str(response.url):
        raise httpx.HTTPError(f"Product URL resolved outside catalog: {response.url}")
    soup = BeautifulSoup(response.text, "lxml")
    page_text = _text(soup)
    name = _text(soup.select_one("h1")) or link.name
    description = _description(soup)
    test_type_text = page_text
    job_levels = _split_list(_field_from_labels(soup, ["Job Level", "Job Levels", "Level"]))
    languages = _split_list(_field_from_labels(soup, ["Language", "Languages"]))
    remote_testing = _parse_bool(_field_from_labels(soup, ["Remote Testing", "Remote"]))
    adaptive_irt = _parse_bool(_field_from_labels(soup, ["Adaptive/IRT", "Adaptive IRT", "IRT"]))
    duration = _parse_duration(_field_from_labels(soup, ["Duration", "Assessment Length"]) or page_text)
    product = {
        "name": name,
        "url": link.url,
        "description": description,
        "test_type": _extract_test_type(test_type_text),
        "job_levels": job_levels,
        "languages": languages,
        "remote_testing": remote_testing,
        "adaptive_irt": adaptive_irt,
        "duration_minutes": duration,
    }
    logging.info("Scraped product: %s %s", product["name"], product["url"])
    return product


async def scrape_catalog(output_path: Path = OUTPUT_PATH) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    headers = {"User-Agent": "shl-recommender-bot/1.0 (+offline catalog build)"}
    async with httpx.AsyncClient(headers=headers) as client:
        if not await _allowed_by_robots(client, CATALOG_URL):
            raise RuntimeError("robots.txt does not allow scraping the SHL catalog URL")
        first = await _get(client, CATALOG_URL)
        product_links: dict[str, ProductLink] = {}
        for url in _catalog_urls(first.text):
            try:
                page = first if url == CATALOG_URL else await _get(client, url)
            except httpx.HTTPError as exc:
                logging.warning("Skipping catalog page %s: %s", url, exc)
                continue
            for link in _extract_links(page.text):
                product_links[link.url] = link

        products = []
        for link in product_links.values():
            try:
                products.append(await _scrape_product(client, link))
            except httpx.HTTPError as exc:
                logging.warning("Skipping product %s: %s", link.url, exc)

    payload = {"scraped_at": datetime.now(UTC).isoformat(), "products": products}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logging.info("Wrote %s products to %s", len(products), output_path)
    return payload


if __name__ == "__main__":
    asyncio.run(scrape_catalog())
