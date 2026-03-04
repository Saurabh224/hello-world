#!/usr/bin/env python3
"""Agent to download and display Andrej Karpathy's ML-related Twitter posts via RSS mirrors."""

from __future__ import annotations

import argparse
import html
import re
import sys
import textwrap
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Iterable, List

DEFAULT_RSS_URL = "https://nitter.net/karpathy/rss"
DEFAULT_ML_KEYWORDS = {
    "ml",
    "machine learning",
    "ai",
    "neural",
    "model",
    "llm",
    "training",
    "transformer",
    "deep learning",
    "gpt",
    "inference",
    "dataset",
    "cuda",
    "pytorch",
    "research",
}


@dataclass
class Post:
    title: str
    link: str
    published: str
    summary: str

    @property
    def published_datetime(self) -> datetime | None:
        if not self.published:
            return None
        try:
            return parsedate_to_datetime(self.published)
        except (TypeError, ValueError):
            return None


class KarpathyMLAgent:
    """Downloads and filters Andrej Karpathy posts for ML content."""

    def __init__(self, rss_url: str = DEFAULT_RSS_URL, keywords: Iterable[str] | None = None):
        self.rss_url = rss_url
        self.keywords = {k.lower() for k in (keywords or DEFAULT_ML_KEYWORDS)}

    def fetch_feed_xml(self, timeout: float = 15.0) -> str:
        req = urllib.request.Request(
            self.rss_url,
            headers={
                "User-Agent": "karpathy-ml-agent/1.0 (+https://github.com)",
                "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.8",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not download feed from {self.rss_url}: {exc}") from exc

    @staticmethod
    def _clean_text(raw: str | None) -> str:
        if not raw:
            return ""
        without_tags = re.sub(r"<[^>]+>", " ", raw)
        unescaped = html.unescape(without_tags)
        return re.sub(r"\s+", " ", unescaped).strip()

    def parse_posts(self, xml_text: str) -> List[Post]:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise RuntimeError(f"Could not parse RSS feed XML: {exc}") from exc

        posts: List[Post] = []
        for item in root.findall("./channel/item"):
            title = self._clean_text(item.findtext("title"))
            link = self._clean_text(item.findtext("link"))
            published = self._clean_text(item.findtext("pubDate"))
            summary = self._clean_text(item.findtext("description"))
            posts.append(Post(title=title, link=link, published=published, summary=summary))

        posts.sort(key=lambda p: p.published_datetime or datetime.min, reverse=True)
        return posts

    def filter_ml_posts(self, posts: Iterable[Post]) -> List[Post]:
        ml_posts: List[Post] = []
        for post in posts:
            corpus = f"{post.title} {post.summary}".lower()
            if any(keyword in corpus for keyword in self.keywords):
                ml_posts.append(post)
        return ml_posts

    def download_ml_posts(self, timeout: float = 15.0) -> List[Post]:
        xml = self.fetch_feed_xml(timeout=timeout)
        posts = self.parse_posts(xml)
        return self.filter_ml_posts(posts)


def format_posts(posts: Iterable[Post], limit: int = 10) -> str:
    selected = list(posts)[:limit]
    if not selected:
        return "No ML posts found."

    lines = []
    for i, post in enumerate(selected, start=1):
        body = textwrap.shorten(post.summary or post.title, width=200, placeholder="…")
        lines.append(
            f"{i}. {post.title or '(no title)'}\n"
            f"   Date: {post.published or 'unknown'}\n"
            f"   Link: {post.link or 'N/A'}\n"
            f"   Snippet: {body}"
        )
    return "\n\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and show Andrej Karpathy ML Twitter posts.")
    parser.add_argument("--url", default=DEFAULT_RSS_URL, help="RSS URL for Karpathy timeline mirror")
    parser.add_argument("--limit", type=int, default=10, help="Number of posts to display")
    parser.add_argument(
        "--keyword",
        action="append",
        default=None,
        help="Add extra ML keyword filters (can be used multiple times)",
    )

    args = parser.parse_args(argv)

    agent = KarpathyMLAgent(rss_url=args.url, keywords=args.keyword or DEFAULT_ML_KEYWORDS)
    try:
        posts = agent.download_ml_posts()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_posts(posts, limit=args.limit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
