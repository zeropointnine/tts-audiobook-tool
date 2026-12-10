import unittest

from tts_audiobook_tool.text_ops.epub_section_skip_detector import EpubSectionSkipDetector


class StubEpubItem:
    def __init__(self, properties=None):
        self.properties = properties or []


def make_toc_links(count=6) -> str:
    links = "".join(f'<li><a href="chapter{i}.xhtml">Chapter {i}</a></li>' for i in range(1, count + 1))
    return f"<html><body><h1>Contents</h1><ol>{links}</ol></body></html>"


def make_newsletter_signup_html() -> str:
    # Modeled on the Yen Press signup page found at the end of a real imported epub.
    return (
        "<html><body>"
        "<p>Thank you for buying this ebook, published by Yen On.</p>"
        "<p>To get news about the latest manga and light novels, along with special offers "
        "and exclusive content, sign up for the Yen Press newsletter.</p>"
        "<p><a href=\"https://www.yenpress.com/booklink\">Sign Up</a></p>"
        "<p>Or visit us at www.yenpress.com/booklink</p>"
        "</body></html>"
    )


def make_praise_section_html() -> str:
    # Modeled on the "Praise for ..." back-matter pages from the corpus audit: review quotes
    # with dash attributions under a short heading line.
    return (
        "<html><body>"
        "<p>Praise for The Example</p>"
        "<p>\u201cA dazzlingly complex, twisting tale.\u201d \u2014Jane Doe, author of Other Books</p>"
        "<p>\u201cBrilliant, light-years beyond anything else.\u201d \u2014Publishers Weekly</p>"
        "</body></html>"
    )


class TestEpubSectionSkipDetector(unittest.TestCase):
    def test_detect_publication_metadata_skip_by_href_when_early(self):
        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=0,
            readable_spine_count=10,
            href="Text/copyright.xhtml",
            title="Copyright",
            html="<html><body><p>Copyright page</p></body></html>",
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "copyright page")

    def test_detect_publication_metadata_skips_labeled_section_in_back_scan_window(self):
        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=16,
            readable_spine_count=20,
            href="Text/copyright.xhtml",
            title="Copyright",
            html="<html><body><p>Copyright page</p></body></html>",
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "copyright page")

    def test_detect_publication_metadata_does_not_skip_labeled_section_in_middle(self):
        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=EpubSectionSkipDetector.FRONT_MATTER_SKIP_SCAN_LIMIT,
            readable_spine_count=20,
            href="Text/copyright.xhtml",
            title="Copyright",
            html="<html><body><p>Copyright page</p></body></html>",
        )

        self.assertFalse(decision.should_skip)

    def test_detect_publication_metadata_does_not_use_content_signals_after_scan_limit(self):
        html = """
        <html><body>
            <p>Copyright © 2024 Example Press.</p>
            <p>All rights reserved.</p>
            <p>ISBN 978-1-2345-6789-0</p>
        </body></html>
        """

        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=EpubSectionSkipDetector.FRONT_MATTER_SKIP_SCAN_LIMIT,
            readable_spine_count=20,
            href="Text/backmatter.xhtml",
            title="",
            html=html,
        )

        self.assertFalse(decision.should_skip)
        self.assertEqual(decision.reason, "")

    def test_detect_publication_metadata_skip_by_multiple_content_signals_when_early(self):
        html = """
        <html><body>
            <p>Copyright © 2024 Example Press.</p>
            <p>All rights reserved.</p>
            <p>ISBN 978-1-2345-6789-0</p>
        </body></html>
        """

        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=2,
            readable_spine_count=10,
            href="Text/section01.xhtml",
            title="",
            html=html,
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "copyright page")

    def test_detect_publication_metadata_does_not_skip_real_chapter_with_single_copyright_word(self):
        html = """
        <html><body>
            <h1>Chapter 3</h1>
            <p>The lawyer mentioned copyright once during a long conversation.</p>
            <p>Then the story continued without any publication metadata.</p>
        </body></html>
        """

        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=3,
            readable_spine_count=10,
            href="Text/chapter03.xhtml",
            title="Chapter 3",
            html=html,
        )

        self.assertFalse(decision.should_skip)

    def test_detect_publication_metadata_does_not_skip_ordinary_early_chapter(self):
        html = """
        <html><body>
            <h1>Prologue</h1>
            <p>The rain started before dawn.</p>
        </body></html>
        """

        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=1,
            readable_spine_count=10,
            href="Text/prologue.xhtml",
            title="Prologue",
            html=html,
        )

        self.assertFalse(decision.should_skip)

    def test_detect_publication_metadata_does_not_skip_epigraph_section(self):
        html = """
        <html><body>
            <p>First, reality was suspended. All breaches to Inca protocol occurred at once: the rules governing personal contact (visual, oral, and corporal), drinking, and eating were broken.</p>
            <p>—Gonzolo Lamana, in “Beyond Exoticization and Likeness: Alterity and the Production of Sense in a Colonial Encounter,” Comparative Studies in Society and History 47, no. 1 (2005): 4–39</p>
            <p>To ravage, to slaughter, to usurp under false titles—this they name empire; and where they make a desert, they call it peace.</p>
            <p>—Tacitus (quoting Calgacus), Agricola 30</p>
        </body></html>
        """

        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=1,
            readable_spine_count=10,
            href="Text/epigraph.xhtml",
            title="epigraph",
            html=html,
        )

        self.assertFalse(decision.should_skip)

    def test_detect_publication_metadata_skip_imprint_by_title_when_early(self):
        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=1,
            readable_spine_count=10,
            href="Text/section001.xhtml",
            title="Publisher Imprint",
            html="<html><body><p>Example Press</p></body></html>",
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "copyright page")

    def test_detect_publication_metadata_skip_colophon_by_href_when_early(self):
        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=1,
            readable_spine_count=10,
            href="Text/colophon.xhtml",
            title="",
            html="<html><body><p>Publisher credits</p></body></html>",
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "copyright page")

    def test_detect_publication_metadata_skips_labeled_section_corroborated_by_content_beyond_scan_limit(self):
        # Mirrors a light novel whose 7 image-only cover/insert pages pushed the copyright page
        # to readable spine index 8, beyond both scan windows.
        html = """
        <html><body>
            <h1>Copyright</h1>
            <p>The Eminence in Shadow 06</p>
            <p>DAISUKE AIZAWA</p>
            <p>Translation by Nathaniel Hiroshi Thrasher</p>
            <p>Copyright © 2025 by Yen Press, LLC</p>
            <p>All rights reserved.</p>
            <p>First published in Japan in 2023 by KADOKAWA CORPORATION, Tokyo.</p>
            <p>English translation © 2025 by Yen Press, LLC</p>
            <p>Library of Congress Cataloging-in-Publication Data</p>
            <p>ISBNs: 979-8-8554-0698-6 (hardcover)</p>
        </body></html>
        """

        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=8,
            readable_spine_count=64,
            href="Text/copyright.xhtml",
            title="Copyright",
            html=html,
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "copyright page")

    def test_detect_publication_metadata_does_not_skip_labeled_weakly_signaled_section_beyond_scan_limit(self):
        decision = EpubSectionSkipDetector.detect_publication_metadata_skip(
            readable_spine_index=8,
            readable_spine_count=64,
            href="Text/copyright.xhtml",
            title="Copyright",
            html="<html><body><p>Copyright page</p></body></html>",
        )

        self.assertFalse(decision.should_skip)
        self.assertEqual(decision.reason, "")

    def test_is_text_bearing_spine_document_ignores_image_only_pages(self):
        self.assertFalse(EpubSectionSkipDetector.is_text_bearing_spine_document(
            '<html><body><div class="wrap"><img src="insert001.jpg"/></div></body></html>'
        ))
        self.assertTrue(EpubSectionSkipDetector.is_text_bearing_spine_document(
            "<html><body><p>Copyright page</p></body></html>"
        ))

    def test_detect_table_of_contents_skip_by_href_and_link_structure(self):
        decision = EpubSectionSkipDetector.detect_table_of_contents_skip(
            readable_spine_index=1,
            readable_spine_count=10,
            href="Text/toc.xhtml",
            title="",
            html=make_toc_links(),
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "table of contents")

    def test_detect_table_of_contents_skip_by_heading_and_link_structure(self):
        decision = EpubSectionSkipDetector.detect_table_of_contents_skip(
            readable_spine_index=1,
            readable_spine_count=10,
            href="Text/section001.xhtml",
            title="",
            html=make_toc_links(),
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "table of contents")

    def test_detect_table_of_contents_skip_by_link_density_and_short_lines(self):
        html = "<html><body>" + "".join(f'<p><a href="c{i}.xhtml">Part {i}</a></p>' for i in range(1, 7)) + "</body></html>"

        decision = EpubSectionSkipDetector.detect_table_of_contents_skip(
            readable_spine_index=1,
            readable_spine_count=10,
            href="Text/frontmatter.xhtml",
            title="",
            html=html,
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "table of contents")

    def test_detect_table_of_contents_size_ceiling(self):
        # Protect bundled reading content for every TOC signal, including a single-file book.
        for signal in ("href", "heading", "links"):
            for word_count in (3000, 3001):
                with self.subTest(signal=signal, word_count=word_count):
                    heading = "<h1>Contents</h1>" if signal == "heading" else ""
                    links = "".join(f'<p><a href="#c{i}">Chapter</a></p>' for i in range(6))
                    padding_words = word_count - 6 - (1 if heading else 0)
                    html = f'<html><body>{heading}{links}<p>{"story " * padding_words}</p></body></html>'
                    decision = EpubSectionSkipDetector.detect_table_of_contents_skip(
                        readable_spine_index=0,
                        readable_spine_count=1,
                        href="Text/contents.xhtml" if signal == "href" else "Text/book.xhtml",
                        title="",
                        html=html,
                    )

                    self.assertEqual(decision.should_skip, word_count == 3000)

    def test_detect_table_of_contents_does_not_skip_short_lines_without_links(self):
        html = "<html><body>" + "".join(f"<p>Short line {i}</p>" for i in range(1, 10)) + "</body></html>"

        decision = EpubSectionSkipDetector.detect_table_of_contents_skip(
            readable_spine_index=1,
            readable_spine_count=10,
            href="Text/frontmatter.xhtml",
            title="",
            html=html,
        )

        self.assertFalse(decision.should_skip)

    def test_detect_table_of_contents_does_not_skip_chapter_with_few_links(self):
        html = """
        <html><body>
            <h1>Chapter 1</h1>
            <p>See <a href="note.xhtml">note</a> for details.</p>
            <p>The story continued.</p>
        </body></html>
        """

        decision = EpubSectionSkipDetector.detect_table_of_contents_skip(
            readable_spine_index=1,
            readable_spine_count=10,
            href="Text/chapter01.xhtml",
            title="Chapter 1",
            html=html,
        )

        self.assertFalse(decision.should_skip)

    def test_detect_table_of_contents_skips_labeled_toc_in_back_scan_window(self):
        decision = EpubSectionSkipDetector.detect_table_of_contents_skip(
            readable_spine_index=16,
            readable_spine_count=20,
            href="Text/toc.xhtml",
            title="Contents",
            html=make_toc_links(),
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "table of contents")

    def test_detect_table_of_contents_does_not_skip_labeled_toc_in_middle(self):
        decision = EpubSectionSkipDetector.detect_table_of_contents_skip(
            readable_spine_index=EpubSectionSkipDetector.FRONT_MATTER_SKIP_SCAN_LIMIT,
            readable_spine_count=20,
            href="Text/toc.xhtml",
            title="Contents",
            html=make_toc_links(),
        )

        self.assertFalse(decision.should_skip)

    def test_detect_table_of_contents_does_not_use_weak_link_density_after_scan_limit(self):
        html = "<html><body>" + "".join(f'<p><a href="c{i}.xhtml">Part {i}</a></p>' for i in range(1, 7)) + "</body></html>"

        decision = EpubSectionSkipDetector.detect_table_of_contents_skip(
            readable_spine_index=EpubSectionSkipDetector.FRONT_MATTER_SKIP_SCAN_LIMIT,
            readable_spine_count=20,
            href="Text/backmatter.xhtml",
            title="",
            html=html,
        )

        self.assertFalse(decision.should_skip)

    def test_is_navigation_document_by_item_id(self):
        self.assertTrue(EpubSectionSkipDetector.is_navigation_document(
            item_id="nav",
            href="Text/chapter01.xhtml",
            item=StubEpubItem(),
        ))

    def test_is_navigation_document_by_basename(self):
        self.assertTrue(EpubSectionSkipDetector.is_navigation_document(
            item_id="item1",
            href="OPS/nav.xhtml",
            item=StubEpubItem(),
        ))

    def test_is_navigation_document_by_property(self):
        self.assertTrue(EpubSectionSkipDetector.is_navigation_document(
            item_id="item1",
            href="OPS/document.xhtml",
            item=StubEpubItem(properties=["nav"]),
        ))

    def test_is_likely_empty_non_reading_section(self):
        self.assertTrue(EpubSectionSkipDetector.is_likely_empty_non_reading_section(
            href="Text/title-page.xhtml",
            title="Title Page",
        ))

    def test_does_not_identify_ordinary_section_as_likely_empty_non_reading(self):
        self.assertFalse(EpubSectionSkipDetector.is_likely_empty_non_reading_section(
            href="Text/chapter01.xhtml",
            title="Chapter 1",
        ))

    def test_detect_promotional_section_skip_near_end_of_spine(self):
        # The Yen Press-style signup page from the back-matter audit: several distinct marketing
        # phrases in a short section at the very end of the spine.
        decision = EpubSectionSkipDetector.detect_promotional_section_skip(
            readable_spine_index=35,
            readable_spine_count=36,
            html=make_newsletter_signup_html(),
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "promotional page")

    def test_detect_promotional_section_skips_within_wider_promotional_window(self):
        # Publisher "discover your next read" pages can sit a few sections above the final
        # copyright page, beyond BACK_MATTER_SKIP_SCAN_LIMIT.
        decision = EpubSectionSkipDetector.detect_promotional_section_skip(
            readable_spine_index=76,
            readable_spine_count=82,
            html=make_newsletter_signup_html(),
        )

        self.assertTrue(decision.should_skip)

    def test_detect_promotional_section_does_not_skip_outside_promotional_window(self):
        # Position constrains the rule: identical content mid-spine is not promotional matter.
        decision = EpubSectionSkipDetector.detect_promotional_section_skip(
            readable_spine_index=76 - EpubSectionSkipDetector.PROMOTIONAL_BACK_SCAN_LIMIT,
            readable_spine_count=82,
            html=make_newsletter_signup_html(),
        )

        self.assertFalse(decision.should_skip)

    def test_detect_promotional_section_requires_minimum_signals(self):
        # "About the Author" bios often append a single sign-up sentence; two signals are below
        # the threshold so real bios are kept.
        html = "<html><body><p>About the Author</p><p>Jane Doe writes fantasy novels. " \
               "You can sign up for email updates here.</p></body></html>"

        decision = EpubSectionSkipDetector.detect_promotional_section_skip(
            readable_spine_index=35,
            readable_spine_count=36,
            html=html,
        )

        self.assertFalse(decision.should_skip)

    def test_detect_promotional_section_ignores_long_sections(self):
        # A long section is reading content even if it happens to mention marketing phrases.
        filler = "<p>" + "The caravan rolled on through the pass while the storm gathered. " * 40 + "</p>"
        html = f"<html><body>{filler}<p>sign up for our newsletter, mailing list, and special offers</p></body></html>"

        decision = EpubSectionSkipDetector.detect_promotional_section_skip(
            readable_spine_index=35,
            readable_spine_count=36,
            html=html,
        )

        self.assertFalse(decision.should_skip)

    def test_detect_praise_skip_with_heading_and_attributions(self):
        # The common back-matter shape: a "Praise for ..." heading followed by quoted reviews.
        decision = EpubSectionSkipDetector.detect_praise_or_ad_card_skip(
            readable_spine_index=35,
            readable_spine_count=36,
            html=make_praise_section_html(),
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "praise or ad page")

    def test_detect_praise_skip_in_front_matter(self):
        # Endorsement pages appear at the start of some books too (The Narrator audit example).
        decision = EpubSectionSkipDetector.detect_praise_or_ad_card_skip(
            readable_spine_index=0,
            readable_spine_count=13,
            html=make_praise_section_html(),
        )

        self.assertTrue(decision.should_skip)

    def test_detect_praise_heading_guard_rejects_long_prose_lines(self):
        # A chapter opening whose first line merely starts with "Praise for ..." runs past the
        # heading length guard, so it is not treated as an endorsement heading.
        prose = (
            "<html><body><p>Praise for the king rang out across the hall that morning, "
            "echoing off the stone walls of the keep as the banners stirred.</p>"
            "<p>The ceremony continued for hours.</p></body></html>"
        )

        decision = EpubSectionSkipDetector.detect_praise_or_ad_card_skip(
            readable_spine_index=35,
            readable_spine_count=36,
            html=prose,
        )

        self.assertFalse(decision.should_skip)

    def test_detect_praise_heading_requires_corroboration(self):
        # A short heading-like line with no attribution or quote structure (prose, not an
        # endorsement page) does not trigger the skip.
        html = "<html><body><p>Praise for the lost heir</p><p>was all anyone discussed.</p></body></html>"

        decision = EpubSectionSkipDetector.detect_praise_or_ad_card_skip(
            readable_spine_index=35,
            readable_spine_count=36,
            html=html,
        )

        self.assertFalse(decision.should_skip)

    def test_detect_praise_skip_via_attribution_pattern_without_heading(self):
        # Heading-less endorsement pages are caught by the secondary path: several dash
        # attributions plus quotes (the 36 Streets front-blurb audit example).
        html = (
            "<html><body>"
            "<p>\u201cGlowing and hallucinatory.\u201d \u2014Richard Morgan, author of Altered Carbon</p>"
            "<p>\u201cBrutal, brooding, brilliant.\u201d \u2014Publishers Weekly</p>"
            "<p>\u201cCyberpunk with soul.\u201d \u2014Library Journal (starred review)</p>"
            "<p>\u201cA nasty new-future gleam.\u201d \u2014Kirkus Reviews</p>"
            "</body></html>"
        )

        decision = EpubSectionSkipDetector.detect_praise_or_ad_card_skip(
            readable_spine_index=0,
            readable_spine_count=101,
            html=html,
        )

        self.assertTrue(decision.should_skip)
        self.assertEqual(decision.reason, "praise or ad page")

    def test_detect_praise_does_not_skip_middle_of_spine(self):
        # Position constrains the rule even when heading and attributions are present.
        decision = EpubSectionSkipDetector.detect_praise_or_ad_card_skip(
            readable_spine_index=40,
            readable_spine_count=100,
            html=make_praise_section_html(),
        )

        self.assertFalse(decision.should_skip)

    def test_detect_praise_ignores_long_sections(self):
        # A long section is reading content even with an endorsement-style heading.
        filler = "<p>" + "The caravan rolled on through the pass while the storm gathered. " * 100 + "</p>"
        html = f"<html><body><p>Praise for The Example</p>{filler}</body></html>"

        decision = EpubSectionSkipDetector.detect_praise_or_ad_card_skip(
            readable_spine_index=35,
            readable_spine_count=36,
            html=html,
        )

        self.assertFalse(decision.should_skip)


if __name__ == "__main__":
    unittest.main()
