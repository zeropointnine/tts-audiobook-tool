from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape
from typing import Any


@dataclass(frozen=True)
class EpubSectionSkipDecision:
    should_skip: bool = False
    reason: str = ""


class EpubSectionSkipDetector:
    """
    Detects EPUB spine sections that should be skipped before audiobook text extraction.

    The detector centralizes section-level skip policy so `EpubExtractor` can remain focused on
    EPUB orchestration. Public detection methods are named by skip reason and return explicit
    decisions where appropriate, making it clear whether a section is skipped because it is a
    navigation document, publication metadata page, or table-of-contents-like page. Strongly
    labeled publication metadata and table-of-contents sections can be skipped in both the front
    and back scan windows, while weaker content-pattern heuristics are limited to front matter to
    reduce false positives. Two refinements keep those windows meaningful for real books: scan
    windows count only text-bearing sections (spine documents without readable body text, such as
    cover pages and image-only inserts, do not consume scan budget), and a strongly labeled
    publication metadata section is skipped anywhere in the spine when its content independently
    corroborates the label, since a fixed window cannot anticipate unusually long front matter.
    A further back-matter rule skips short publisher newsletter and promotional signup pages,
    identified by several distinct marketing phrases near the end of the spine. A related rule
    skips praise and publisher ad-card sections (runs of review quotes with attributions),
    identified by endorsement headings or attribution structure in the front or back matter.

    These heuristics currently make English-language assumptions. In particular, the publication metadata,
    front/back matter, and table-of-contents keyword lists are English-oriented and should be expanded
    or made language-aware if EPUB import needs robust support for other languages.
    """

    FRONT_MATTER_SKIP_SCAN_LIMIT = 6
    BACK_MATTER_SKIP_SCAN_LIMIT = 4
    CONTENT_ONLY_MAX_WORDS = 700
    CONTENT_ONLY_MAX_CHARS = 4000
    PUBLICATION_METADATA_CONTENT_SIGNAL_THRESHOLD = 2
    TOC_MAX_WORDS = 3000
    TOC_MIN_ANCHORS = 5
    TOC_MIN_LIST_ITEMS = 5
    TOC_MIN_SHORT_LINES = 5
    TOC_SHORT_LINE_MAX_CHARS = 80

    PUBLICATION_METADATA_HREF_TITLE_TERMS = {
        "aboutpublisher",
        "aboutthepublisher",
        "alsoavailable",
        "copyright",
        "copyrgt",
        "colophon",
        "credits",
        "edition",
        "frontmatter",
        "imprint",
        "isbn",
        "legal",
        "license",
        "otherbooks",
        "publisher",
        "publishinghistory",
        "rights",
    }

    TOC_HREF_TITLE_TERMS = {
        "contents",
        "tableofcontents",
        "toc",
    }

    NON_READING_HREF_TITLE_TERMS = {
        "cover",
        "copyright",
        "dedication",
        "halftitle",
        "imprint",
        "landmark",
        "license",
        "nav",
        "title",
        "titlepage",
        "toc",
    }

    # Publisher newsletter / promotional signup pages. An audit of a local epub library found
    # these consistently at or very near the end of the spine (at most 6 text-bearing sections
    # from the end by the time the extractor indexes them), consistently short (22-224 words
    # observed), and carrying 3+ distinct marketing phrases. The scan limit is wider than
    # BACK_MATTER_SKIP_SCAN_LIMIT because publisher "discover your next read" pages sit a few
    # sections above the final copyright page, and skipped sections do not advance the position
    # counter, so the effective distance from the end can exceed the raw text-section distance.
    # The signal threshold is high enough that "About the Author" bios with a single appended
    # sign-up sentence are not caught.
    PROMOTIONAL_BACK_SCAN_LIMIT = 8
    PROMOTIONAL_MAX_WORDS = 300
    PROMOTIONAL_MIN_SIGNALS = 3

    PROMOTIONAL_TEXT_SIGNALS = {
        "bonus content",
        "book picks",
        "book recommendations",
        "competitions",
        "discover your next",
        "email updates",
        "exclusive",
        "follow us",
        "for more information",
        "great read",
        "hear about",
        "like us on",
        "limited editions",
        "mailing list",
        "membership",
        "new releases",
        "newsletter",
        "reading list",
        "sign up",
        "signup",
        "sneak peeks",
        "special offers",
        "stay connected",
        "subscribe",
        "up-to-date news",
        "visit us",
    }

    # Praise ("Praise for ...") and publisher ad-card ("Also available from ...") sections:
    # runs of review quotes with attributions, plus short synopses of other books. A corpus
    # audit measured them at most 7 extractor-indexed sections from the end (distance grows
    # beyond the physical distance because skipped sections do not advance the position
    # counter), at most 777 words, and endorsement headings on short standalone lines. Quote
    # density alone is not a usable signal — dialogue-heavy chapters routinely carry more
    # quote marks than any praise page — so detection relies on heading phrasing or on
    # attribution lines combined with quotes.
    PRAISE_BACK_SCAN_LIMIT = 8
    PRAISE_MAX_WORDS = 900
    PRAISE_HEADING_MAX_CHARS = 60
    PRAISE_HEADING_LINES_TO_CHECK = 3
    PRAISE_MIN_ATTRIBUTIONS = 4
    PRAISE_MIN_QUOTES = 4

    # Heading phrases must sit on a short standalone line; a prose line merely beginning
    # "Praise for the king rang out..." is either too long or lacks attribution structure.
    PRAISE_HEADING_RE = re.compile(
        r"^\s*(?:praise for|also available|reviews? for|what people are saying|"
        r"acclaim for|endorsements?)\b",
        re.IGNORECASE,
    )

    PRAISE_ATTRIBUTION_RE = re.compile(
        r"(?:^\s*[—–-]\s+\S"
        r"|new york times bestselling"
        r"|bestselling author"
        r"|author of"
        r"|publishers weekly"
        r"|library journal"
        r"|starred review"
        r"|kirkus"
        r"|booklist)",
        re.IGNORECASE,
    )

    NAV_DOCUMENT_BASENAMES = {
        "nav.html",
        "nav.xhtml",
        "toc.html",
        "toc.xhtml",
    }

    PUBLICATION_METADATA_TEXT_SIGNALS = {
        "all rights reserved",
        "copyright",
        "copyrighted material",
        "cover design by",
        "cover image",
        "cover illustration",
        "ebook isbn",
        "edited by",
        "first published",
        "interior design by",
        "isbn",
        "library of congress",
        "no part of this book may be reproduced",
        "printed in",
        "published by",
        "publishing history",
        "this edition",
        "translation copyright",
        "without permission of the publisher",
    }

    @staticmethod
    def is_navigation_document(item_id: str, href: str, item: Any) -> bool:
        if item_id.lower() == "nav":
            return True
        if EpubSectionSkipDetector.basename_lower(href) in EpubSectionSkipDetector.NAV_DOCUMENT_BASENAMES:
            return True
        try:
            properties = getattr(item, "properties", [])
            if "nav" in properties:
                return True
        except Exception:
            pass
        return False

    @staticmethod
    def detect_publication_metadata_skip(
            readable_spine_index: int,
            readable_spine_count: int,
            href: str,
            title: str,
            html: str
    ) -> EpubSectionSkipDecision:
        has_label_signal = EpubSectionSkipDetector.has_publication_metadata_href_or_title_signal(href, title)
        is_in_scan_window = EpubSectionSkipDetector.is_within_front_or_back_matter_scan_limit(
            readable_spine_index,
            readable_spine_count,
        )
        if has_label_signal and is_in_scan_window:
            return EpubSectionSkipDecision(True, "publication metadata href or title signal")

        text = EpubSectionSkipDetector.html_to_text_preview(html)
        signal_count = 0
        if EpubSectionSkipDetector.is_short_enough_for_content_based_publication_metadata_skip(text):
            signal_count = EpubSectionSkipDetector.count_publication_metadata_text_signals(text)
        has_corroborating_content = signal_count >= EpubSectionSkipDetector.PUBLICATION_METADATA_CONTENT_SIGNAL_THRESHOLD

        # A strongly labeled section whose content independently corroborates the label is safe to
        # skip anywhere in the spine: image-only inserts and other front matter can push copyright
        # pages beyond the fixed scan windows, and mid-spine reading content does not carry multiple
        # publication metadata phrases in a section this short.
        if has_label_signal and has_corroborating_content:
            return EpubSectionSkipDecision(
                True,
                f"publication metadata href/title signal plus text signals ({signal_count})",
            )

        if not has_label_signal and EpubSectionSkipDetector.is_within_front_matter_scan_limit(readable_spine_index) \
                and has_corroborating_content:
            return EpubSectionSkipDecision(True, f"publication metadata text signals ({signal_count})")

        return EpubSectionSkipDecision()

    @staticmethod
    def detect_table_of_contents_skip(
            readable_spine_index: int,
            readable_spine_count: int,
            href: str,
            title: str,
            html: str
    ) -> EpubSectionSkipDecision:
        # A spine document can contain both an embedded TOC and the entire book. Never
        # discard a large reading document just because it also has TOC-like structure.
        text = EpubSectionSkipDetector.html_to_text_preview(html)
        if len(text.split()) > EpubSectionSkipDetector.TOC_MAX_WORDS:
            return EpubSectionSkipDecision()

        has_href_or_title_signal = EpubSectionSkipDetector.has_table_of_contents_href_or_title_signal(href, title)
        has_heading_signal = EpubSectionSkipDetector.has_table_of_contents_heading_signal(html)
        anchor_count = EpubSectionSkipDetector.count_html_anchors(html)
        list_item_count = EpubSectionSkipDetector.count_html_list_items(html)
        short_line_count = EpubSectionSkipDetector.count_short_text_lines(html)
        has_link_structure = anchor_count >= EpubSectionSkipDetector.TOC_MIN_ANCHORS or list_item_count >= EpubSectionSkipDetector.TOC_MIN_LIST_ITEMS
        has_short_line_pattern = short_line_count >= EpubSectionSkipDetector.TOC_MIN_SHORT_LINES
        is_early_spine_section = EpubSectionSkipDetector.is_within_front_matter_scan_limit(readable_spine_index)
        is_in_scan_window = EpubSectionSkipDetector.is_within_front_or_back_matter_scan_limit(
            readable_spine_index,
            readable_spine_count,
        )

        if is_in_scan_window and has_href_or_title_signal and has_link_structure:
            return EpubSectionSkipDecision(True, "table of contents href/title signal plus link structure")
        if is_in_scan_window and has_heading_signal and has_link_structure:
            return EpubSectionSkipDecision(True, "table of contents heading signal plus link structure")
        if is_early_spine_section and anchor_count >= EpubSectionSkipDetector.TOC_MIN_ANCHORS and has_short_line_pattern:
            return EpubSectionSkipDecision(True, "table of contents link density and short-line pattern")

        return EpubSectionSkipDecision()

    @staticmethod
    def detect_promotional_section_skip(
            readable_spine_index: int,
            readable_spine_count: int,
            html: str
    ) -> EpubSectionSkipDecision:
        """
        Detects short publisher newsletter / promotional signup sections near the end of the book.

        These are marketing pages ("sign up for our newsletter", "discover your next great
        read", publisher website/social links) rather than reading content. The rule requires
        the section to sit in the back scan window, be short, and carry several distinct
        promotional phrases, so single incidental phrases in real content do not trigger it.
        """
        if not EpubSectionSkipDetector.is_within_promotional_scan_limit(
                readable_spine_index, readable_spine_count):
            return EpubSectionSkipDecision()

        text = EpubSectionSkipDetector.html_to_text_preview(html)
        if not EpubSectionSkipDetector.is_short_enough_for_promotional_skip(text):
            return EpubSectionSkipDecision()

        signal_count = EpubSectionSkipDetector.count_promotional_text_signals(text)
        if signal_count < EpubSectionSkipDetector.PROMOTIONAL_MIN_SIGNALS:
            return EpubSectionSkipDecision()

        return EpubSectionSkipDecision(True, f"promotional text signals ({signal_count})")

    @staticmethod
    def detect_praise_or_ad_card_skip(
            readable_spine_index: int,
            readable_spine_count: int,
            html: str
    ) -> EpubSectionSkipDecision:
        """
        Detects praise ("Praise for ...") and publisher ad-card ("Also available from ...")
        sections: runs of review quotes with attributions, or short synopses of other books.

        The primary path requires an endorsement heading on a short standalone line plus
        attribution/quote structure, so a prose line that merely begins with "Praise for"
        does not match. A secondary heading-less path (many attribution lines plus quotes)
        covers endorsement pages that omit the heading. Both paths are limited to the
        front/back scan windows and to short sections.
        """
        in_scan_window = (
            EpubSectionSkipDetector.is_within_front_matter_scan_limit(readable_spine_index)
            or EpubSectionSkipDetector.is_within_praise_back_scan_limit(
                readable_spine_index, readable_spine_count)
        )
        if not in_scan_window:
            return EpubSectionSkipDecision()

        text = EpubSectionSkipDetector.html_to_text_preview(html).strip()
        if not text:
            return EpubSectionSkipDecision()
        if len(re.findall(r"\w+", text)) > EpubSectionSkipDetector.PRAISE_MAX_WORDS:
            return EpubSectionSkipDecision()

        attribution_count = EpubSectionSkipDetector.count_praise_attribution_lines(text)
        quote_count = text.count("\u201c") + text.count("\u2018")

        heading_line = EpubSectionSkipDetector.extract_praise_heading_line(text)
        if heading_line and (attribution_count >= 1 or quote_count >= EpubSectionSkipDetector.PRAISE_MIN_QUOTES):
            return EpubSectionSkipDecision(
                True,
                f"praise or ad-card heading signal ({attribution_count} attribution lines)",
            )

        if not heading_line \
                and attribution_count >= EpubSectionSkipDetector.PRAISE_MIN_ATTRIBUTIONS \
                and quote_count >= EpubSectionSkipDetector.PRAISE_MIN_QUOTES:
            return EpubSectionSkipDecision(
                True,
                f"praise or ad-card attribution and quote pattern ({attribution_count} attribution lines)",
            )

        return EpubSectionSkipDecision()

    @staticmethod
    def extract_praise_heading_line(text: str) -> str:
        """
        The first endorsement-heading line, if any.

        Only short lines within the first few non-empty lines qualify: real headings are
        standalone titles like "Praise for The Traitor", while prose that starts with one
        of the heading phrases runs on and is usually longer.
        """
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in lines[:EpubSectionSkipDetector.PRAISE_HEADING_LINES_TO_CHECK]:
            if len(line) > EpubSectionSkipDetector.PRAISE_HEADING_MAX_CHARS:
                continue
            if EpubSectionSkipDetector.PRAISE_HEADING_RE.match(line):
                return line
        return ""

    @staticmethod
    def count_praise_attribution_lines(text: str) -> int:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return sum(1 for line in lines if EpubSectionSkipDetector.PRAISE_ATTRIBUTION_RE.search(line))

    @staticmethod
    def is_likely_empty_non_reading_section(href: str, title: str) -> bool:
        text = EpubSectionSkipDetector.normalize_key_text(f"{href} {title}")
        return any(term in text for term in EpubSectionSkipDetector.NON_READING_HREF_TITLE_TERMS)

    @staticmethod
    def is_text_bearing_spine_document(html: str) -> bool:
        """
        Whether a spine document carries any readable body text.

        Cover pages and image-only inserts do not, so they should not consume front/back matter
        scan budget when the caller computes scan-window positions.
        """
        return bool(EpubSectionSkipDetector.html_to_text_preview(html))

    @staticmethod
    def is_within_front_matter_scan_limit(readable_spine_index: int) -> bool:
        return readable_spine_index < EpubSectionSkipDetector.FRONT_MATTER_SKIP_SCAN_LIMIT

    @staticmethod
    def is_within_back_matter_scan_limit(readable_spine_index: int, readable_spine_count: int) -> bool:
        return readable_spine_index >= max(0, readable_spine_count - EpubSectionSkipDetector.BACK_MATTER_SKIP_SCAN_LIMIT)

    @staticmethod
    def is_within_front_or_back_matter_scan_limit(readable_spine_index: int, readable_spine_count: int) -> bool:
        return (
            EpubSectionSkipDetector.is_within_front_matter_scan_limit(readable_spine_index)
            or EpubSectionSkipDetector.is_within_back_matter_scan_limit(readable_spine_index, readable_spine_count)
        )

    @staticmethod
    def has_publication_metadata_href_or_title_signal(href: str, title: str) -> bool:
        text = EpubSectionSkipDetector.normalize_key_text(f"{href} {title}")
        return any(term in text for term in EpubSectionSkipDetector.PUBLICATION_METADATA_HREF_TITLE_TERMS)

    @staticmethod
    def has_table_of_contents_href_or_title_signal(href: str, title: str) -> bool:
        text = EpubSectionSkipDetector.normalize_key_text(f"{href} {title}")
        return any(term in text for term in EpubSectionSkipDetector.TOC_HREF_TITLE_TERMS)

    @staticmethod
    def has_table_of_contents_heading_signal(html: str) -> bool:
        heading_text = " ".join(re.findall(r"(?is)<(?:h1|h2|title|strong|b)[^>]*>(.*?)</(?:h1|h2|title|strong|b)>", html)[:4])
        heading_text = EpubSectionSkipDetector.html_to_text_preview(heading_text)
        return EpubSectionSkipDetector.has_table_of_contents_text_signal(heading_text)

    @staticmethod
    def has_table_of_contents_text_signal(text: str) -> bool:
        normalized = EpubSectionSkipDetector.normalize_key_text(text)
        return any(term in normalized for term in EpubSectionSkipDetector.TOC_HREF_TITLE_TERMS)

    @staticmethod
    def count_publication_metadata_text_signals(text: str) -> int:
        normalized = EpubSectionSkipDetector.normalize_content_text(text)
        return sum(1 for signal in EpubSectionSkipDetector.PUBLICATION_METADATA_TEXT_SIGNALS if signal in normalized)

    @staticmethod
    def is_within_promotional_scan_limit(readable_spine_index: int, readable_spine_count: int) -> bool:
        return readable_spine_index >= max(0, readable_spine_count - EpubSectionSkipDetector.PROMOTIONAL_BACK_SCAN_LIMIT)

    @staticmethod
    def is_within_praise_back_scan_limit(readable_spine_index: int, readable_spine_count: int) -> bool:
        return readable_spine_index >= max(0, readable_spine_count - EpubSectionSkipDetector.PRAISE_BACK_SCAN_LIMIT)

    @staticmethod
    def count_promotional_text_signals(text: str) -> int:
        normalized = EpubSectionSkipDetector.normalize_content_text(text)
        return sum(1 for signal in EpubSectionSkipDetector.PROMOTIONAL_TEXT_SIGNALS if signal in normalized)

    @staticmethod
    def is_short_enough_for_promotional_skip(text: str) -> bool:
        text = text.strip()
        if not text:
            return False
        return len(re.findall(r"\w+", text)) <= EpubSectionSkipDetector.PROMOTIONAL_MAX_WORDS

    @staticmethod
    def is_short_enough_for_content_based_publication_metadata_skip(text: str) -> bool:
        text = text.strip()
        if not text:
            return False
        word_count = len(re.findall(r"\w+", text))
        return word_count <= EpubSectionSkipDetector.CONTENT_ONLY_MAX_WORDS or len(text) <= EpubSectionSkipDetector.CONTENT_ONLY_MAX_CHARS

    @staticmethod
    def count_html_anchors(html: str) -> int:
        return len(re.findall(r"(?is)<a\b[^>]*\bhref\s*=", html))

    @staticmethod
    def count_html_list_items(html: str) -> int:
        return len(re.findall(r"(?is)<li\b", html))

    @staticmethod
    def count_short_text_lines(html: str) -> int:
        lines = [line.strip() for line in EpubSectionSkipDetector.html_to_text_preview(html).splitlines()]
        lines = [line for line in lines if line]
        return sum(1 for line in lines if len(line) <= EpubSectionSkipDetector.TOC_SHORT_LINE_MAX_CHARS)

    @staticmethod
    def html_to_text_preview(html: str) -> str:
        text = re.sub(r"(?is)<(script|style|head|nav|svg)[^>]*>.*?</\1>", " ", html)
        text = re.sub(r"(?i)<br\s*/?>", "\n", text)
        text = re.sub(r"(?i)</(p|div|section|article|h[1-6]|li|tr|blockquote|a)>", "\n", text)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = unescape(text).replace("\xa0", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        return text.strip()

    @staticmethod
    def normalize_key_text(text: str) -> str:
        text = unescape(text).lower()
        return re.sub(r"[^a-z0-9]+", "", text)

    @staticmethod
    def normalize_content_text(text: str) -> str:
        text = unescape(text).lower().replace("\xa0", " ")
        text = text.replace("©", " copyright ")
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def basename_lower(path: str) -> str:
        path = path.replace("\\", "/")
        return path.rsplit("/", 1)[-1].lower()
