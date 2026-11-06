# Recenzja zbioru przykładów do fiszek – runda 2 (końcowa)

Recenzent niezależny, 2026-10-14. Sprawdzono 10 poprawionych par, nową macierz krzyżową (`cross_matrix` / `LEAK`) w `measure.py` oraz zmiany w `research_notes.md`. `measure.py` przechodzi: 28 × OK, 0 FAIL, 56 rekordów. Każde uruchomienie nadpisuje `examples.jsonl`.

## Werdykt

**Wszystkie 10 poprawionych par: PASS.** Trzy z nich mają zastrzeżenie, które nie blokuje użycia (ALD 1, ALD 2, MATTR 2). Cały zbiór liczy teraz **28/28 PASS** i zalecam użyć wszystkich par, z zastrzeżeniami opisanymi niżej. Żadnej pary nie trzeba wykluczać.

**Pary PASS z rundy 1 są niezmienione.** Wszystkie ich metryki są identyczne co do cyfry z rundy 1, także liczby słów:
- density 0,0892/0,0833;
- TNW 249/140 i 254/145;
- wszystkie 12 par Engelhardta;
- wordcount 64/110 i 61/111.

Drobne poprawki zgłoszone w rundzie 1 nie zostały naniesione, co jest dopuszczalne:
- kolejność D_kapcie w density-2;
- „I to ostatnia” w repetitions-3 absent.

## Poprawione pary

| Fiszka | Para | Werdykt | Uzasadnienie |
|---|---|---|---|
| Coelho 2021 L1 ↑ | 1 | PASS | **Naturalność:** powtórzenia stop-words usunięte. Zostały ekspresywne „szuka, szuka”, „cicho, cicho”, „małą, małą żabkę”, a dygresja „ten pies to ma w ogóle pecha” brzmi żywo. **Wierność:** około 6 pętli treściowych na 142 słowa (w tym „kret, chyba kret” po usunięciu „chyba”); absent ma L1 = 0. **Metryki:** 2,2 vs 0; repetitions 3,5/100, czyli zanieczyszczenie Engelhardtem spadło z 7,7. **Przecieki:** brak, TNW i LSC idą zgodnie z ADHD. |
| Coelho 2021 L1 ↑ | 2 | PASS | Powtórzenia stoją w miejscach wahania („a tam taki... gryzoń, gryzoń jakiś”, „a to... rogi, rogi, to jeleń”). Brzmi jak szukanie słowa, a nie jak mechaniczne podwajanie. Wynik 1,75 vs 0. LSC jest teraz zgodne z ADHD (11,25 vs 16,25), więc przeciek z rundy 1 zniknął. |
| Coelho 2021 LSC ↓ | 1 | PASS | Rotację synonimów zastąpiła dygresja („u babci na działce były krety”, „Dobra, gdzie ja byłem. Ul.”, „kiedyś miałem podobną książkę o misiu”). Brzmi jak prawdziwy dorosły. Absent jest uporządkowany i już nie robotyczny. Wynik 6,4 vs 23,0 przy równej długości (133/132). **Przecieki:** brak. MATTR present 0,89 vs 0,78 to inna populacja, więc nie przecieka. |
| Coelho 2021 LSC ↓ | 2 | PASS | Fragmentaryczność i autopoprawka („Pszczoły... nie, najpierw ul”) oraz dygresja („mój pies kiedyś tak utknął w wiadrze”) brzmią naturalnie. Wynik 12,0 vs 18,8 to umiarkowany, realistyczny kontrast. **Drobiazg:** w absent „pszczoły gonią pieska” i „chłopiec z pieskiem” są nieco infantylne, ale akceptowalne. |
| Frontiers ALD ↓ | 1 | PASS (zastrzeżenie) | Absent ma teraz głos tej samej nastolatki z kilkoma konkretami (krzesło w kuchni, krzyżówki, radio). Literackie sentencje zniknęły. Zdanie „To było dziwne.” wygląda na dopisane mechanicznie, ale ujdzie. Wynik 0,34 vs 0,45. **Przeciek:** spójność 32 vs 28 sztuk, bo niski ALD oznacza więcej zaimków i spójników. Jest strukturalny i opisany w notatkach. **Nie używać ALD-1 present jako przykładu niskiej spójności.** |
| Frontiers ALD ↓ | 2 | PASS (zastrzeżenie) | Absent jest naturalny („bałem się, że zapomnę chwyty”, „mój brat krzyczał najgłośniej”). Wynik 0,41 vs 0,52. **Zastrzeżenie:** para niesie też bardzo silny kontrast MATTR (0,76 vs 0,92, czyli 0,16). To więcej niż w samych parach MATTR. Kierunek jest zgodny z ADHD, więc to nie jest LEAK, ale test fiszki MATTR odpali na tym tekście mocniej niż test ALD. Do testów izolowanych lepiej używać ALD-1. |
| Frontiers MATTR ↓ | 1 | PASS | Żargon żeglarski usunięty. Oba teksty brzmią jak ta sama nastolatka („najlepsze wakacje w życiu”). Wynik 0,83 vs 0,91. ALD też jest niższe w present (0,50 vs 0,58), zgodnie z ADHD. |
| Frontiers MATTR ↓ | 2 | PASS (drobiazg) | Konstrukt z rundy 1 („Kapsel… Kapsel… z Kapslem”) zniknął i polszczyzna jest naturalna („dałem mu na imię Kapsel”, „ciągnie na smyczy”). Wynik 0,84 vs 0,90. **Drobiazg:** rationale wymienia „no i”, którego w tekście nie ma; trzeba to poprawić w rationale. |
| Frontiers textual_cohesion ↓ | 1 | PASS | Styl telegraficzny usunięty. Present to naturalny, krótszy tekst (72 vs 108 słów), co jest zgodne z artykułem (efekt CS = efekt długości). Wynik 17 vs 33 sztuk. **Przeciek:** ALD 0,50 vs 0,48 i MATTR 0,89 vs 0,88, czyli różnice w granicach szumu (≤ 0,02). Pokrywa się z fiszką wordcount, co jest udokumentowane. |
| Frontiers textual_cohesion ↓ | 2 | PASS | Naturalny („chyba pół godziny i byłem przerażony”). 68 vs 104 słowa, wynik 18 vs 26 sztuk, udział na 100 słów praktycznie równy (26,5 vs 25,0), czyli wierny artykułowi. Przecieków brak. |

## Ocena tezy generatora: „luki ALD ≈ 0,11 i MATTR ≈ 0,07 nie da się sensownie zmniejszyć”

Jako skalę szumu przyjmuję przypadkowe różnice w parach Frontiers, które *nie* celują w daną miarę: wordcount i cohesion.
- MATTR różni się w nich o 0,00–0,03.
- ALD różni się w nich o 0,02–0,035.

**MATTR ≈ 0,065–0,08: przyjmuję tezę.** To 2–4 razy więcej niż szum. Luka 0,03–0,04 byłaby nieodróżnialna od przypadkowej zmienności tekstu, więc dalsze zmniejszanie mija się z celem.

**ALD ≈ 0,11: przyjmuję częściowo.** To 3–5 razy więcej niż szum, więc da się zejść do ~0,06–0,07 bez utraty rozróżnialności. Nie jest to jednak konieczne, a obecna wartość nie jest już karykaturą (było 0,36).

**Uwaga do interpretacji wyników** (powinna trafić do pracy): w artykule różnice grup to ≤ 0,02 przy SD 0,02–0,07. Pary ALD i MATTR są więc celowo przerysowane i sprawdzają, czy system *rozpoznaje kierunek cechy*. Nie pokazują, jak wygląda typowy tekst nastolatka z ADHD. Na pojedynczym realnym tekście te dwie cechy mają znikomą moc dyskryminacyjną. Notatki to uczciwie opisują („wyraźne, ale nie skrajne”).

## Macierz krzyżowa (`LEAK`)

**Implementacja jest poprawna.** Porównuje present z absent dla pozostałych fiszek tego samego artykułu, z kierunkiem ADHD z `SIBLINGS`. Pozostałe przecieki:

- **TNW 1–2:** L1 0,22/0,11 vs 0,33, różnica marginalna.
- **wordcount 1–2:** wyższe MATTR w krótszym tekście, co jest artefaktem długości. Nie używać krótkich tekstów wordcount jako przykładów niskiego MATTR.
- **ALD-1:** spójność. Opisane w tabeli wyżej.
- **cohesion-1:** ALD i MATTR, w granicach szumu.

Przecieki, które nie są oznaczone `LEAK`, ale zaburzają izolację cechy:
- ALD-2 to silny kontrast MATTR (0,16);
- pary L1 mają repetitions 3,3–3,5/100, czyli są też „present” dla fiszek Engelhardta. To inna populacja i nieuniknione, bo L1 to powtórzenia słów.

## Rekomendacja końcowa

**Używać:** wszystkich 28 par.

Zastrzeżenia do protokołu testów:
1. **ALD-1 present:** nie używać jako przykładu niskiej spójności.
2. **ALD-2:** przy teście izolowanym ALD oznaczyć, że para niesie też silny kontrast MATTR.
3. **Teksty present z wordcount i cohesion:** nie używać jako przykładów niskiego MATTR.
4. **Present z unfilled_pauses i repetitions:** nie używać jako „absent” dla disfluencies.
5. **Przerysowanie we Frontiers ALD/MATTR i w dysfluencjach Engelhardta (4–10/100 słów vs ~1,5):** traktować jako testy kierunku, a nie realistycznego natężenia.
6. **Coelho 2018 density:** artykuł nie testował różnicy statystycznie (n = 3 vs 2), więc fiszka ma słabe oparcie dowodowe. Obie pary mają identyczną strukturę (0,0892 vs 0,0833).

**Wykluczyć:** żadnej.

**Kosmetyka nieblokująca:**
- rationale w MATTR-2 („no i”);
- kolejność D_kapcie w density-2;
- „I to ostatnia” w repetitions-3 absent.
