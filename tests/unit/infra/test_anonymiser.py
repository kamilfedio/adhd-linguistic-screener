import pytest

from adhd_screener.conversation import Anonymiser
from adhd_screener.infra.anonymiser import (
    RegexAnonymiser,
    _name_forms,
    _replace,
    _truecase,
)

pytestmark = pytest.mark.unit

PII = "Pisz na jan.k@example.pl, dzwoń +48 601 234 567, PESEL 87031212345."
PLAIN = "Rano nie mogę się skupić, więc robię listę zadań i piję kawę."


def test_the_regex_anonymiser_removes_pii_and_keeps_plain_text() -> None:
    anonymiser: Anonymiser = RegexAnonymiser()
    secrets = ["jan.k@", "601 234 567", "87031212345"]
    out = anonymiser.anonymise(PII)
    assert not [s for s in secrets if s in out]
    assert anonymiser.anonymise(out) == out
    assert anonymiser.anonymise(PLAIN) == PLAIN


def test_a_typed_bracket_does_not_hide_a_name() -> None:
    assert _replace("szef [NOWAK] dzwonił", [(6, 11, "[OSOBA]")]) == (
        "szef [[OSOBA]] dzwonił"
    )


def test_the_regex_layer_types_dates_and_postal_codes() -> None:
    out = RegexAnonymiser().anonymise(
        "Urodzona 12 marca 1987, 30-001 Kraków, 1987-03-12."
    )
    assert out == "Urodzona [DATA], [MIEJSCE] Kraków, [DATA]."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Konto PL61 1090 1014 0000 0712 1981 2874 jest moje.",
            "Konto [NUMER] jest moje.",
        ),
        ("Konto 61109010140000071219812874.", "Konto [NUMER]."),
        (
            "Dowód ABC 123456, NIP 123-456-32-18, a 1234567890 też.",
            "Dowód [NUMER], NIP [NUMER], a [NUMER] też.",
        ),
        (
            "Spotkanie 12 marca, potem 3 listopada 2020 i 5.04.87.",
            "Spotkanie [DATA], potem [DATA] i [DATA].",
        ),
        (
            "Mieszkam na ul. lipowa 12 i na lipowej 5.",
            "Mieszkam na [MIEJSCE] i na [MIEJSCE].",
        ),
        ("Mieszkam przy ulicy kwiatowej 7/3.", "Mieszkam przy [MIEJSCE]."),
    ],
)
def test_the_regex_layer_covers_ids_dates_without_a_year_and_streets(
    text: str, expected: str
) -> None:
    assert RegexAnonymiser().anonymise(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Mam 3.5 razy więcej, o 3.30 wyszedłem, w maju padało.",
        "Na ulicy ludzie chodzą, a ulica jest głośna.",
        "Kupiłem 1234 sztuki, rachunek 12 zł.",
        "Wróciłem na pierwszej lekcji, na stronie 12 nic nie było.",
    ],
)
def test_the_regex_layer_leaves_ordinary_numbers_and_words(text: str) -> None:
    assert RegexAnonymiser().anonymise(text) == text


def test_given_names_are_capitalised_for_ner_only_when_they_are_declined_names() -> (
    None
):
    forms = _name_forms()
    assert {"marka", "markiem", "kasi", "zosią", "agnieszki", "tomkiem"} <= forms
    assert not {"pola", "polu", "maja", "inna", "lubie"} & forms
    text = "byłem u marka i kasi, na polu i w maju"
    shadow = _truecase(text)
    assert shadow == "byłem u Marka i Kasi, na polu i w maju"
    assert len(shadow) == len(text)


def test_the_regex_layer_leaves_no_email_phone_or_pesel() -> None:
    from tools.eval_anonymiser import residual

    pii = [
        ("EMAIL", "ola42@example.pl"),
        ("PHONE", "+48 601 234 567"),
        ("PESEL", "87031212345"),
    ]
    text = " ".join(f"Mój {kind} to {value}, zapisz." for kind, value in pii)
    assert residual(RegexAnonymiser(), text, pii) == [(k, False) for k, _ in pii]
