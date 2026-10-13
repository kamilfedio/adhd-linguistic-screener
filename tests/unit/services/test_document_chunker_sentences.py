import pytest

from adhd_screener.services.document_chunker import (
    DocumentChunker,
    normalize_sentence,
)


def split(text: str) -> list[str]:
    chunker = DocumentChunker(max_chars=3000, overlap_sentences=0)
    return [sentence for sentence, _, _ in chunker._split_sentences(text)]  # pyright: ignore[reportPrivateUsage]


ARTICLE_INLINE_CASES = [
    (
        "Differences were significant (p < .001). The effect was small (η2 = .004).",
        [
            "Differences were significant (p < .001).",
            "The effect was small (η2 = .004).",
        ],
    ),
    (
        "The mean was .05 lower in the ADHD group. No other effects emerged.",
        ["The mean was .05 lower in the ADHD group.", "No other effects emerged."],
    ),
    (
        "Bonferroni-corrected alpha was set at p = .0125. Results are shown below.",
        [
            "Bonferroni-corrected alpha was set at p = .0125.",
            "Results are shown below.",
        ],
    ),
    (
        "Coelho et al. (2021) found similar effects. We replicated them.",
        ["Coelho et al. (2021) found similar effects.", "We replicated them."],
    ),
    (
        "As shown in Fig. 1, the networks differed. See also Fig. 2.",
        ["As shown in Fig. 1, the networks differed.", "See also Fig. 2."],
    ),
    (
        "Several markers, e.g. pauses, were coded. Others were not.",
        ["Several markers, e.g. pauses, were coded.", "Others were not."],
    ),
    (
        "Symptoms, i.e. inattention, were rated. Ratings were reliable.",
        ["Symptoms, i.e. inattention, were rated.", "Ratings were reliable."],
    ),
    (
        "ADHD vs. controls differed in LSC. No age effect was found.",
        ["ADHD vs. controls differed in LSC.", "No age effect was found."],
    ),
    (
        "This is consistent with prior work [5-12]. However, effects vary.",
        ["This is consistent with prior work [5-12].", "However, effects vary."],
    ),
    (
        "Available at https://doi.org/10.1371/journal.pone.0245113. Data are public.",
        [
            "Available at https://doi.org/10.1371/journal.pone.0245113.",
            "Data are public.",
        ],
    ),
    (
        "Participants were assigned to the ADHD group. Symptoms were rated by parents.",
        [
            "Participants were assigned to the ADHD group.",
            "Symptoms were rated by parents.",
        ],
    ),
    (
        "Children reported more symptoms. Teachers agreed.",
        ["Children reported more symptoms.", "Teachers agreed."],
    ),
    (
        "The sample (N = 66) was recruited in 2019. Mean age was 14.5 years.",
        ["The sample (N = 66) was recruited in 2019.", "Mean age was 14.5 years."],
    ),
    (
        "Dr. Smith supervised the coding. Two raters were trained.",
        ["Dr. Smith supervised the coding.", "Two raters were trained."],
    ),
    (
        "Raters were blind to diagnosis (cf. Section 2.3). "
        "Agreement was high (κ = .82).",
        [
            "Raters were blind to diagnosis (cf. Section 2.3).",
            "Agreement was high (κ = .82).",
        ],
    ),
    (
        "Scores ranged from 0 to 3 (approx. 1.5 on average). See Table 1.",
        ["Scores ranged from 0 to 3 (approx. 1.5 on average).", "See Table 1."],
    ),
    (
        "Effects were found in the U.S. sample only. The Brazilian sample showed none.",
        [
            "Effects were found in the U.S. sample only.",
            "The Brazilian sample showed none.",
        ],
    ),
    (
        "Speech was transcribed verbatim, e.g., fillers were kept. "
        "Transcripts were checked.",
        [
            "Speech was transcribed verbatim, e.g., fillers were kept.",
            "Transcripts were checked.",
        ],
    ),
    (
        "Was the effect robust? Yes, it was.",
        ["Was the effect robust?", "Yes, it was."],
    ),
    (
        'He said "stop." Then he left.',
        ['He said "stop."', "Then he left."],
    ),
    (
        "No. of words was counted. Mean length was 8.2 words.",
        ["No. of words was counted.", "Mean length was 8.2 words."],
    ),
    (
        "Effect sizes were moderate (d = 0.5; 95% CI [.21, .79]). "
        "No outliers were removed.",
        [
            "Effect sizes were moderate (d = 0.5; 95% CI [.21, .79]).",
            "No outliers were removed.",
        ],
    ),
    (
        "The groups were matched on IQ, sex, etc. Age differed slightly.",
        ["The groups were matched on IQ, sex, etc.", "Age differed slightly."],
    ),
    (
        "Mean age was 26. Participants were students.",
        ["Mean age was 26.", "Participants were students."],
    ),
]

STRUCTURE_CASES = [
    (
        "#### Results\nChildren with ADHD produced fewer words.",
        ["#### Results", "Children with ADHD produced fewer words."],
    ),
    (
        "## 2. Methods\nParticipants were recruited online.",
        ["## 2. Methods", "Participants were recruited online."],
    ),
    (
        "| Group | N | Mean |\n| ADHD | 25 | 3.5 |\n| TD | 41 | 2.9 |",
        ["| Group | N | Mean |", "| ADHD | 25 | 3.5 |", "| TD | 41 | 2.9 |"],
    ),
    (
        "## Discussion\n\nOur findings suggest that LSC is reduced.",
        ["## Discussion", "Our findings suggest that LSC is reduced."],
    ),
    (
        "1. Introduction\nADHD is common in adults.",
        ["1. Introduction", "ADHD is common in adults."],
    ),
    (
        "1. Wstęp\nTekst wstępu. Drugie zdanie.",
        ["1. Wstęp", "Tekst wstępu.", "Drugie zdanie."],
    ),
    (
        "2.1 Participants\nParticipants were 75 young adults.",
        ["2.1 Participants", "Participants were 75 young adults."],
    ),
    (
        "Received: June 13, 2020\n\nAccepted:\n\nDecember 23, 2020",
        ["Received: June 13, 2020", "Accepted:", "December 23, 2020"],
    ),
    (
        "Pierwsze zdanie.\n\n---\n\nDrugie zdanie.",
        ["Pierwsze zdanie.", "Drugie zdanie."],
    ),
]

NOTES_PL_CASES = [
    (
        "Pacjent ok. 30 lat. Zgłasza problemy z koncentracją.",
        ["Pacjent ok. 30 lat.", "Zgłasza problemy z koncentracją."],
    ),
    (
        "Problemy m.in. z planowaniem i organizacją. Zapomina o terminach.",
        ["Problemy m.in. z planowaniem i organizacją.", "Zapomina o terminach."],
    ),
    (
        "Tzw. hiperfokus na grach. Rodzice zaniepokojeni.",
        ["Tzw. hiperfokus na grach.", "Rodzice zaniepokojeni."],
    ),
    (
        "Objawy tzw. rozkojarzenia widoczne podczas rozmowy. Często zmienia temat.",
        [
            "Objawy tzw. rozkojarzenia widoczne podczas rozmowy.",
            "Często zmienia temat.",
        ],
    ),
    (
        "Wizyta 12.03.2024 o godz. 14.30. Pacjent spóźniony.",
        ["Wizyta 12.03.2024 o godz. 14.30.", "Pacjent spóźniony."],
    ),
    (
        "Konsultacja z dr Nowak. Zalecenia bez zmian.",
        ["Konsultacja z dr Nowak.", "Zalecenia bez zmian."],
    ),
    (
        "Konsultacja u dr. Nowaka w 2023 r. Diagnoza potwierdzona.",
        ["Konsultacja u dr. Nowaka w 2023 r.", "Diagnoza potwierdzona."],
    ),
    (
        "Skierowanie od prof. Kowalskiego. Termin za 2 tygodnie.",
        ["Skierowanie od prof. Kowalskiego.", "Termin za 2 tygodnie."],
    ),
    (
        "Wynik testu 3,5 pkt. Poprzednio 2,8 pkt.",
        ["Wynik testu 3,5 pkt.", "Poprzednio 2,8 pkt."],
    ),
    (
        "pacjent mówi szybko\nczęsto gubi wątek\nwraca do tematu po kilku zdaniach",
        [
            "pacjent mówi szybko",
            "często gubi wątek",
            "wraca do tematu po kilku zdaniach",
        ],
    ),
    (
        "Mówi dużo, nie kończy zdań. często przerywa.",
        ["Mówi dużo, nie kończy zdań.", "często przerywa."],
    ),
    (
        "Mama mówi, że w szkole jest ok. Nauczyciele mają inne zdanie.",
        ["Mama mówi, że w szkole jest ok.", "Nauczyciele mają inne zdanie."],
    ),
    (
        "Rozmowa trwała ok. 45 min. Pacjent zmęczony.",
        ["Rozmowa trwała ok. 45 min.", "Pacjent zmęczony."],
    ),
    (
        "Pacjent spóźnił się... Znowu.",
        ["Pacjent spóźnił się...", "Znowu."],
    ),
    (
        "Mówi, że... no nie wie, co dalej.",
        ["Mówi, że... no nie wie, co dalej."],
    ),
    (
        "W dzieciństwie np. nie mógł usiedzieć w ławce. Często wychodził z klasy.",
        [
            "W dzieciństwie np. nie mógł usiedzieć w ławce.",
            "Często wychodził z klasy.",
        ],
    ),
    (
        "Ważne!!! Sprawdzić interakcje leków.",
        ["Ważne!!!", "Sprawdzić interakcje leków."],
    ),
    (
        "Spotkanie przełożone na 15.04. Proszę o kontakt.",
        ["Spotkanie przełożone na 15.04.", "Proszę o kontakt."],
    ),
    (
        "Wg mamy ma ok. 5 przyjaciół, tj. kolegów z klasy. Relacje dobre.",
        ["Wg mamy ma ok. 5 przyjaciół, tj. kolegów z klasy.", "Relacje dobre."],
    ),
    (
        "Wywiad: mgr Wiśniewska, lek. Zając. Obecni rodzice.",
        ["Wywiad: mgr Wiśniewska, lek. Zając.", "Obecni rodzice."],
    ),
]

NOTES_EN_CASES = [
    (
        "pt reports trouble focusing at work\nsleeps ~5h\nno meds currently",
        ["pt reports trouble focusing at work", "sleeps ~5h", "no meds currently"],
    ),
    (
        "Session at 2.30 p.m. went well. Pt engaged.",
        ["Session at 2.30 p.m. went well.", "Pt engaged."],
    ),
    (
        "talked a lot. kept switching topics.",
        ["talked a lot.", "kept switching topics."],
    ),
    (
        "Dx confirmed by Dr. Lee on 03/12/2024. Follow-up in 3 wks.",
        ["Dx confirmed by Dr. Lee on 03/12/2024.", "Follow-up in 3 wks."],
    ),
    (
        "approx. 20 min late. again.",
        ["approx. 20 min late.", "again."],
    ),
    (
        "Notes: patient was late again. Seems distracted, e.g. checked phone 5x.",
        ["Notes: patient was late again.", "Seems distracted, e.g. checked phone 5x."],
    ),
]

TRANSCRIPT_CASES = [
    (
        "eee... no więc poszedłem do sklepu [pauza] i zapomniałem po co. "
        "No i wróciłem.",
        [
            "eee... no więc poszedłem do sklepu [pauza] i zapomniałem po co.",
            "No i wróciłem.",
        ],
    ),
    (
        "no i wtedy... A wiesz co, nieważne.",
        ["no i wtedy...", "A wiesz co, nieważne."],
    ),
    (
        "I was like... you know... totally lost. Then I left.",
        ["I was like... you know... totally lost.", "Then I left."],
    ),
    (
        "INT: Co robiłeś wczoraj?\nPAC: No... grałem.\nINT: Długo?",
        ["INT: Co robiłeś wczoraj?", "PAC: No... grałem.", "INT: Długo?"],
    ),
    (
        "tak tak. nie no. dobra.",
        ["tak tak.", "nie no.", "dobra."],
    ),
    (
        "i potem [śmiech] i potem mama przyszła",
        ["i potem [śmiech] i potem mama przyszła"],
    ),
    (
        "Byłem tam o 14.30 czy coś. Potem wróciłem.",
        ["Byłem tam o 14.30 czy coś.", "Potem wróciłem."],
    ),
    (
        "[pauza] no nie wiem. Może jutro.",
        ["[pauza] no nie wiem.", "Może jutro."],
    ),
]

LIST_CASES = [
    (
        "Wskaźniki:\n- krótsze teksty\n- mniejsza liczba słów\n\nInterpretacja:\nMoże.",
        [
            "Wskaźniki: - krótsze teksty - mniejsza liczba słów",
            "Interpretacja:",
            "Może.",
        ],
    ),
    (
        "1. wywiad z rodzicami\n2. kwestionariusz ASRS\n3. kontrola za miesiąc",
        ["1. wywiad z rodzicami 2. kwestionariusz ASRS 3. kontrola za miesiąc"],
    ),
    (
        "- forgets appointments\n- loses keys daily\n- interrupts others",
        ["- forgets appointments - loses keys daily - interrupts others"],
    ),
    (
        "Opis zjawiska. Objawy to:\n- brak uwagi\n- impulsywność",
        ["Opis zjawiska.", "Objawy to: - brak uwagi - impulsywność"],
    ),
    (
        "- pierwszy punkt\n  ciąg dalszy punktu\n- drugi punkt",
        ["- pierwszy punkt ciąg dalszy punktu - drugi punkt"],
    ),
]

INLINE_ENUMERATION_CASES = [
    (
        "Previous studies reported language problems such as: 1) less overall recall "
        "of story units, more sequence errors [6,7]; 2) misinterpretations [7]; "
        "3) fewer verbal production, fewer utterances [8]. All those characteristics "
        "matter.",
        [
            "Previous studies reported language problems such as: 1) less overall "
            "recall of story units, more sequence errors [6,7]; 2) misinterpretations "
            "[7]; 3) fewer verbal production, fewer utterances [8].",
            "All those characteristics matter.",
        ],
    ),
    (
        "Exclusion criteria were: a) IQ lower than 80; b) current or past diagnosis "
        "of language disorders; c) presence of severe anxious-depressive state (1); "
        "d) altered consciousness due to substance abuse (1). Participants were "
        "students.",
        [
            "Exclusion criteria were: a) IQ lower than 80; b) current or past "
            "diagnosis of language disorders; c) presence of severe anxious-depressive "
            "state (1); d) altered consciousness due to substance abuse (1).",
            "Participants were students.",
        ],
    ),
    (
        "The steps were: 1. Open the file. 2. Close it. Then stop.",
        ["The steps were: 1. Open the file.", "2. Close it.", "Then stop."],
    ),
    (
        "Three markers were coded: (i) pauses, (ii) fillers and (iii) repairs. "
        "Coding was blind.",
        [
            "Three markers were coded: (i) pauses, (ii) fillers and (iii) repairs.",
            "Coding was blind.",
        ],
    ),
    (
        "It was published (2021). Participants were 12. (1) Nothing else.",
        ["It was published (2021).", "Participants were 12.", "(1) Nothing else."],
    ),
]

KNOWN_FAILURES = [
    pytest.param(
        "Table 2. Descriptive statistics for both groups. Values are means.",
        ["Table 2. Descriptive statistics for both groups.", "Values are means."],
        marks=pytest.mark.xfail(reason="caption label 'Table 2.' is split off"),
    ),
    pytest.param(
        "Fig 2. Network measures by group.",
        ["Fig 2. Network measures by group."],
        marks=pytest.mark.xfail(reason="caption label 'Fig 2.' is split off"),
    ),
    pytest.param(
        "Pacjent przyszedł z mamą :) Był rozmowny.",
        ["Pacjent przyszedł z mamą :)", "Był rozmowny."],
        marks=pytest.mark.xfail(reason="emoticons are not sentence terminators"),
    ),
    pytest.param(
        "PLoS ONE 16(4): e0245113. https://doi.org/10.1371/journal.pone.0245113",
        ["PLoS ONE 16(4): e0245113. https://doi.org/10.1371/journal.pone.0245113"],
        marks=pytest.mark.xfail(reason="citation line split before the URL"),
    ),
]


@pytest.mark.unit
@pytest.mark.parametrize(("text", "expected"), ARTICLE_INLINE_CASES)
def test_split_article_inline(text: str, expected: list[str]) -> None:
    assert split(text) == expected


@pytest.mark.unit
@pytest.mark.parametrize(("text", "expected"), STRUCTURE_CASES)
def test_split_structure(text: str, expected: list[str]) -> None:
    assert split(text) == expected


@pytest.mark.unit
@pytest.mark.parametrize(("text", "expected"), NOTES_PL_CASES)
def test_split_polish_notes(text: str, expected: list[str]) -> None:
    assert split(text) == expected


@pytest.mark.unit
@pytest.mark.parametrize(("text", "expected"), NOTES_EN_CASES)
def test_split_english_notes(text: str, expected: list[str]) -> None:
    assert split(text) == expected


@pytest.mark.unit
@pytest.mark.parametrize(("text", "expected"), TRANSCRIPT_CASES)
def test_split_transcripts(text: str, expected: list[str]) -> None:
    assert split(text) == expected


@pytest.mark.unit
@pytest.mark.parametrize(("text", "expected"), LIST_CASES)
def test_split_list_blocks(text: str, expected: list[str]) -> None:
    assert split(text) == expected


@pytest.mark.unit
@pytest.mark.parametrize(("text", "expected"), INLINE_ENUMERATION_CASES)
def test_split_inline_enumerations(text: str, expected: list[str]) -> None:
    assert split(text) == expected


@pytest.mark.unit
@pytest.mark.parametrize(("text", "expected"), KNOWN_FAILURES)
def test_split_known_failures(text: str, expected: list[str]) -> None:
    assert split(text) == expected


@pytest.mark.unit
def test_long_list_block_is_split_into_items() -> None:
    items = [f"- punkt numer {index} " + "x" * 80 for index in range(10)]
    text = "Wskaźniki:\n" + "\n".join(items)

    assert split(text) == ["Wskaźniki:", *(normalize_sentence(item) for item in items)]


@pytest.mark.unit
def test_split_offsets_point_into_original_text() -> None:
    text = (
        "# Tytuł\n\n## 1. Metody\nBadanie trwało ok. 3 mies. Wzięło udział 12 osób.\n"
        "Wskaźniki:\n- krótsze teksty\n- mniejsza liczba słów\n\n---\n\n"
        "| A | B |\n| 1 | 2 |\n"
        "Exclusion criteria were: a) IQ lower than 80; b) severe state (1). "
        "Data: https://doi.org/10.1371/journal.pone.0245113, p = .0125.\n"
    )
    chunker = DocumentChunker(max_chars=3000, overlap_sentences=0)

    spans = chunker._split_sentences(text)  # pyright: ignore[reportPrivateUsage]

    assert len(spans) == 9
    for sentence, start, end in spans:
        assert normalize_sentence(text[start:end]) == sentence
        assert not text[start].isspace()
        assert not text[end - 1].isspace()


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "Pacjent przyjmuje leki\n2 razy dziennie",
        "15.04 wizyta kontrolna\nPacjent spokojny.",
        "14.30 spotkanie z mamą\nRozmowa ok.",
    ],
)
def test_numbered_note_lines_are_not_headings(text: str) -> None:
    chunks = DocumentChunker(max_chars=3000, overlap_sentences=0).chunk(text)

    assert [chunk.section for chunk in chunks] == [None]
