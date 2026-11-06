# synthetic_chat

Mały syntetyczny zbiór polskich tekstów pisanych w stylu wiadomości do znajomego lub wpisu na forum.

**Zbiór jest SYNTETYCZNY.** Wszystkie teksty napisał model językowy (Claude) wcielający się w 12 fikcyjnych person (`personas.md`). Nie napisał ich żaden człowiek. Styl może się nadal różnić od prawdziwych ludzi: spodziewaj się tekstów bardziej płynnych i mniej zmiennych niż ludzkie, z "ludzkimi" cechami (literówki, dygresje) wstawionymi umyślnie i dość równomiernie.

## Zawartość

- `personas.md`: karty person.
- `texts.jsonl`: 54 teksty, jeden JSON na linię: `id`, `persona`, `topic`, `variant`, `pair_id`, `text`, `n_words`.
  - 36 `typical`: po 3 na personę, napisane naturalnie dla niej.
  - 18 `scattered`: dla 6 person (P01, P02, P04, P05, P07, P11), po jednej na każdy ich temat. Ta sama osoba i temat co w `typical`, ale napisane od nowa (nie jako edycja), z dygresjami, natychmiastowymi powtórzeniami, samopoprawkami ("znaczy", "a nie, czekaj"), urwanymi myślami i gubieniem wątku. Długość w przybliżeniu ±20% długości wersji `typical`.
  - `pair_id` łączy parę `typical` / `scattered`; dla pozostałych tekstów jest `null`.
- `n_words`: liczba dopasowań `\w+` (regex), 60-181 słów.
- Bez zapisu mowy (bez "yyy", "(.)", wielokropków): zwykły tekst pisany.

## Jak powstał

Teksty napisane ręcznie przez model, bez wywołań API i bez skryptów generujących. Skrypt pomocniczy tylko liczył słowa i walidował JSONL (unikalne id, zakres długości, brak notacji mowy).

## Zamierzone zastosowania

- Kontrola fałszywych alarmów (sanity check): czy miary i fiszki nie flagują zwykłych tekstów.
- Kontrasty w obrębie persony: `typical` vs `scattered` na tym samym temacie (test znaków, pary).
- Test działania potoku na polskim, nieformalnym tekście pisanym.

## NIE zamierzone zastosowania

- Normy lub percentyle (to nie jest próba ludzi).
- Walidacja wykrywania ADHD, czułość/swoistość.
- Cokolwiek klinicznego. Wersje `scattered` to symulacja stylu pisania, nie twierdzenie o ADHD.
- Wnioski o gatunku lub o ludzkiej zmienności (wzorce wstawiał model, więc kołowość: ten sam typ generatora może pasować do tych samych miar).

## Znane słabości

- Wersje `scattered` powtarzają kilka chwytów ("a nie, czekaj", urwane zdanie na końcu, powtórzenia rzeczownika), więc są bardziej schematyczne niż ludzkie.
- Długości są mało zróżnicowane (głównie 65-120 słów, kilka dłuższych).
- Mała liczba person i tekstów; autor jest jeden (model).
