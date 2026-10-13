import html
import re
import unicodedata
from dataclasses import dataclass, field

DEFAULT_BOILERPLATE_HEADINGS = frozenset(
    {
        "acknowledgments",
        "author contributions",
        "conflict of interest",
        "conflict of interest statement",
        "copyright",
        "data availability statement",
        "ethics statement",
        "funding",
        "generative ai statement",
        "publisher's note",
        "references",
        "supplementary material",
    }
)

DEFAULT_BOILERPLATE_LINES = frozenset(
    {
        "citation",
        "correspondence",
        "copyright",
        "edited by",
        "open access",
        "reviewed by",
    }
)


FIGURE_CAPTION_PATTERN = re.compile(r"^(?:fig|figure)\.?\s*\d+[.:]\s", re.IGNORECASE)
FIGURE_LINK_PATTERN = re.compile(
    r"\[?https?://\S+\.g\d{3}\]?(?:\(https?://\S+\.g\d{3}\))?"
)
FIGURE_DOI_SUFFIX_PATTERN = re.compile(r"\s*https?://\S+\.g\d{3}$")


def normalize_fragment_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", normalized).strip()


@dataclass(frozen=True)
class DocumentCleaner:
    boilerplate_headings: frozenset[str] = DEFAULT_BOILERPLATE_HEADINGS
    boilerplate_lines: frozenset[str] = DEFAULT_BOILERPLATE_LINES
    image_placeholders: frozenset[str] = field(
        default_factory=lambda: frozenset({"<!-- image -->"})
    )

    def clean(self, markdown: str) -> str:
        text = markdown.replace("\r\n", "\n").replace("\r", "\n")
        text = html.unescape(text)
        text = self._normalize_ligature_artifacts(text)
        lines = self._remove_formula_blocks(text.split("\n"))
        lines = self._remove_boilerplate_sections(lines)

        cleaned_lines = []
        for line in lines:
            cleaned_line = self._clean_line(line)
            if cleaned_line is not None:
                cleaned_lines.append(cleaned_line)

        cleaned_lines = self._remove_figure_captions(cleaned_lines)

        text = "\n".join(cleaned_lines)
        text = self._normalize_ligature_artifacts(text)
        text = self._normalize_whitespace(text)
        return text.strip() + "\n"

    def _remove_formula_blocks(self, lines: list[str]) -> list[str]:
        kept_lines: list[str] = []
        skipping = False

        for line in lines:
            if line.strip() == "<!-- formula-not-decoded -->":
                skipping = True
                continue

            if skipping and self._parse_heading(line) is None:
                continue

            skipping = False
            kept_lines.append(line)

        return kept_lines

    def _remove_boilerplate_sections(self, lines: list[str]) -> list[str]:
        kept_lines: list[str] = []
        skipping = False
        skipped_heading_level = 0

        for line in lines:
            heading = self._parse_heading(line)

            if heading is not None:
                level, text = heading
                if self._is_boilerplate_heading(text):
                    skipping = True
                    skipped_heading_level = level
                    continue

                if skipping and level <= skipped_heading_level:
                    skipping = False

            if not skipping:
                kept_lines.append(line)

        return kept_lines

    def _remove_figure_captions(self, lines: list[str]) -> list[str]:
        kept_lines: list[str] = []
        removed_caption = False

        for line in lines:
            stripped = line.strip()

            if FIGURE_CAPTION_PATTERN.match(stripped) or FIGURE_LINK_PATTERN.fullmatch(
                stripped
            ):
                removed_caption = True
                continue

            if not stripped:
                kept_lines.append(line)
                continue

            line = FIGURE_DOI_SUFFIX_PATTERN.sub("", line)

            if removed_caption and self._continues_paragraph(kept_lines, stripped):
                while not kept_lines[-1].strip():
                    kept_lines.pop()
                kept_lines[-1] = f"{kept_lines[-1].rstrip()} {line.strip()}"
            else:
                kept_lines.append(line)

            removed_caption = False

        return kept_lines

    def _continues_paragraph(self, kept_lines: list[str], next_line: str) -> bool:
        previous = next(
            (line.strip() for line in reversed(kept_lines) if line.strip()), ""
        )
        return (
            self._is_prose(previous)
            and self._is_prose(next_line)
            and re.search(r"[.!?:][)\"']?$", previous) is None
            and not next_line[0].isupper()
        )

    def _is_prose(self, line: str) -> bool:
        return (
            bool(line)
            and self._parse_heading(line) is None
            and not line.startswith("|")
            and re.fullmatch(r"\[.+\]\(.+\)", line) is None
        )

    def _clean_line(self, line: str) -> str | None:
        stripped = line.strip()
        normalized = self._normalize_heading_text(stripped)
        heading = self._parse_heading(stripped)

        if not stripped:
            return ""

        if stripped in self.image_placeholders:
            return None

        if re.fullmatch(r"\d+\|", stripped):
            return None

        if re.fullmatch(r"\d+\s+.+\(\d{4}\)\.?", stripped):
            return None

        if heading is not None and heading[1] in self.boilerplate_lines:
            return None

        if normalized in self.boilerplate_lines:
            return None

        return line.rstrip()

    def _parse_heading(self, line: str) -> tuple[int, str] | None:
        match = re.match(r"^(#{1,})\s+(.+?)\s*$", line)
        if match is None:
            return None

        heading_level = len(match.group(1))
        heading_text = self._normalize_heading_text(match.group(2))
        return heading_level, heading_text

    def _is_boilerplate_heading(self, text: str) -> bool:
        return (
            text in self.boilerplate_headings
            or re.fullmatch(
                r"figure\s+\d+.*",
                text,
            )
            is not None
        )

    @staticmethod
    def _normalize_heading_text(text: str) -> str:
        text = text.strip().strip("*").strip()
        text = re.sub(r"\s*'\s*", "'", text)
        text = re.sub(r"\s+", " ", text)
        return text.lower()

    @staticmethod
    def _normalize_ligature_artifacts(text: str) -> str:
        text = re.sub(r"([A-Za-z])\s+fi\s+([a-z])", r"\1fi\2", text)
        text = re.sub(r"\bfi\s+([a-z])", r"fi\1", text)
        text = re.sub(r"fi\s+([a-z])", r"fi\1", text)
        text = re.sub(r"([A-Za-z])\s+fl\s+([a-z])", r"\1fl\2", text)
        text = re.sub(r"\bfl\s+([a-z])", r"fl\1", text)
        text = re.sub(r"fl\s+([a-z])", r"fl\1", text)
        return text

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text
