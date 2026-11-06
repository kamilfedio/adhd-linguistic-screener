# Recenzja zbioru przykładów do fiszek – runda 1

Recenzent niezależny, 2026-10-14. Sprawdzono: `pairs.toml`, `measure.py`, `research_notes.md`, `examples.jsonl` (56 rekordów), fiszki z `docs/flashcards_review.csv` oraz artykuły źródłowe w `data/cleaned/`.

## Werdykt ogólny

**18 PASS / 10 FIX.**

- **Bez zastrzeżeń:** Engelhardt (12 par) oraz Coelho 2018 i Coelho 2021 TNW. Teksty brzmią jak prawdziwy opis lub opowieść, kontrast jest minimalny, a kodowanie zgadza się z artykułem.
- **Coelho 2021 L1 i LSC:** kłopot z naturalnością. W L1 cecha jest wepchnięta zbyt gęsto. W LSC zastosowano rotację synonimów, której nie stosuje nikt mówiący spontanicznie.
- **Frontiers ALD, MATTR i spójność:** kłopot z wiernością artykułowi. Tekst kontrolny jest za bardzo literacki, a kontrasty są karykaturalne (≈5–7 SD).
- **Pary do spójności idą wbrew artykułowi.** W artykule grupę ADHD wyróżnia *więcej* „donc/et/avec”, a efekt CS wynika z długości tekstu.

`measure.py` przechodzi bez błędów i liczby się zgadzają (szczegóły niżej). Pamiętaj, że każde uruchomienie nadpisuje `examples.jsonl`. Wynik jest deterministyczny względem `pairs.toml`, a plik został w tej recenzji wygenerowany ponownie.

## Weryfikacja liczb (ręcznie / własny skrypt)

- **density_index 2018:**
  - present: N = 26 różnych składników, E = 29, czyli 2·29/(26·25) = 0,0892 ✓;
  - absent: N = 24, E = 23, czyli 46/552 = 0,0833 ✓;
  - w żadnej sekwencji `plot` nie powtarza się przejście (29/29 i 23/23 unikalnych), więc wynik nie zależy od sposobu liczenia krawędzi.
- **unfilled_pauses-1 present:** 4 pauzy na 66 słów = 6,06 ✓. Wszystkie pauzy leżą między połączonymi kropkami, żadna nie wypada przy powrocie do rozwidlenia (sprawdzone ręcznie we wszystkich parach).
- **repetitions-2 present:** „ta ta”, „i i”, „do do”, czyli 3 na 68 słów = 4,41 ✓.
- **L1-1 present:**
  - po usunięciu stop-words zostaje 76 słów treściowych z sąsiednimi powtórzeniami: żaba, szuka, ul, pszczoły, jeleń, cicho;
  - jest 5 okien po 30 słów, łącznie 12 pętli, czyli średnio 2,4 ✓.
- **Wordcount, ALD, spójność:** długości zgodne z wydrukiem.

## Tabela par

| Fiszka | Para | Werdykt | Uwagi / konkretna poprawka |
|---|---|---|---|
| Coelho 2018 density_index ↑ | 1 | PASS | Głos osoby starszej przekonujący („mówiłam”, „a skąd by inaczej”). Powroty (P02 ×3, P03, P13) są naprawdę w tekście. |
| Coelho 2018 density_index ↑ | 2 | PASS | Naturalne („I pies z oknem... znaczy z okna wypadł”, „nie wiem, świstak”). **Drobiazg:** w tekście „w kapciach jeszcze, i go wziął” D_kapcie stoi przed P09, a w `present_plot` jest odwrotnie; na gęstość to nie wpływa. |
| Coelho 2021 L1 ↑ | 1 | FIX | **1.** Usuń „i i”, „ale ale”, „potem potem”, „jakiś, jakiś”. To stop-words: dają 0 do L1, a podnoszą tylko powtórzenia w sensie Engelhardta (repetitions_per100 = 7,69, czyli ok. 5× poziom ADHD z artykułu). **2.** Popraw rationale, które podaje „i i” jako źródło L1. **3.** Zostaw ekspresywne „szuka, szuka”, „cicho, cicho”, „jeleń, jeleń”. Razem 4–5 powtórzeń treściowych na ~130 słów wystarczy. |
| Coelho 2021 L1 ↑ | 2 | FIX | Powtórzenie stoi przy prawie każdej frazie: „chłopiec, chłopiec”, „pies, pies”, „taki, taki”, „coś, coś”, „sowa, sowa”, „to rogi, to jeleń, jeleń”, „żaby, żaby”, „pa, pa”, w sumie 11 na 128 słów. To brzmi jak mechaniczne podwajanie. **Poprawka:** zostaw 4–5 powtórzeń, umieść je w miejscach wahania (przed nazwą trudnego obiektu, na początku epizodu) i usuń powtórzenia stop-words. „pa, pa” to zleksykalizowane pożegnanie, a nie powtórzenie cechy; lepiej je wymienić. Uwaga: LSC jest tu wyższe niż w absent (19,2 vs 16,25), czyli kontrast idzie wbrew fiszce LSC. |
| Coelho 2021 TNW ↑ | 1 | PASS | Dygresje brzmią żywo („jak moja babcia trzymała w nim ogórki, serio identyczny”, „mama by zabiła”). Efekt uboczny: present ma LSC 11,2 vs 20,5 (kierunek zgodny z ADHD, ale cechy się mieszają). |
| Coelho 2021 TNW ↑ | 2 | PASS | Naturalne („klasyka”, „sowy chyba tak naprawdę nie atakują ludzi, nie wiem”). **Drobiazg:** absent jest trochę pisany („co okazuje się rogami jelenia”); można zmienić na „a to rogi jelenia”. |
| Coelho 2021 LSC ↓ | 1 | FIX | Niskie LSC uzyskano rotacją synonimów („dzieciak / młody / mały”, „słój / szkło”, „kundel”). Tak pisze stylista, a nie mówi dorosły z ADHD. Absent jest robotyczny i przegadany rzeczownikami („Chłopiec szuka żaby w pokoju, pies szuka w słoiku”, „Chłopiec i pies zaglądają za kłodę”). Do tego present ma MATTR 0,93 vs 0,72, czyli wygląda „kontrolnie” dla fiszki MATTR. **Poprawka:** obniż LSC mechanizmem, który działa naturalnie w parach TNW: dygresje, urwane wątki, przeskoki między obrazkami, zaimki i elipsa zamiast nowych nazw, przy podobnej długości. Postaci mają się nazywać zwyczajnie („chłopak”, „pies”). Absent przepisz z normalnymi zaimkami („on”, „go”), a nie powtórzonym rzeczownikiem w każdym zdaniu. |
| Coelho 2021 LSC ↓ | 2 | FIX | Rejestr literacki lub telegraficzny, nie mowa: „płaz cichaczem się wydostaje”, „pusty pojemnik”, „Psiak utknął łbem w szkle”, „Zwierz rusza galopem”, „Para żab plus gromadka maleństw”, „Brzdęk.”, „Psst.”. **Poprawka:** jak w parze 1. Usuń wszystkie te synonimy i równoważniki, a niską rekurencję uzyskaj fragmentarycznością i dygresją. Absent („Chłopiec szuka żaby w butach, piesek szuka w słoiku i zostaje z głową w słoiku”) brzmi jak czytanka; rozluźnij go zaimkami. |
| Engelhardt words_produced ↑ | 1 | PASS | Dopowiedzenia naturalne („Najpierw lewa, bo krótsza”). Proporcja ~1,5× jest bliska artykułowi (63/49 ≈ 1,3×). |
| Engelhardt words_produced ↑ | 2 | PASS | „uwaga, dwie zielone obok siebie” to dobra, realistyczna podpowiedź dla rysującego. |
| Engelhardt words_produced ↑ | 3 | PASS | „coś jak litera Y na boku”, „chyba niczego nie pominąłem, nie?”: brzmi naturalnie. |
| Engelhardt unfilled_pauses ↑ | 1 | PASS | Pauzy poprawnie umieszczone; „(.)” przy powrocie do rozwidlenia słusznie nie jest liczone. 6/100 słów to dużo więcej niż w artykule (≈1,5 dysfluencji/100 łącznie); patrz uwagi globalne. |
| Engelhardt unfilled_pauses ↑ | 2 | PASS | – |
| Engelhardt unfilled_pauses ↑ | 3 | PASS | Pauza „z pomarańczowej (1,3 s) w górę” wypada przy rozwidleniu, ale między połączonymi kropkami, więc jest liczona poprawnie. |
| Engelhardt repetitions ↑ | 1 | PASS | „do... do niebieskiej”, „do tej, do tej” brzmią jak typowe powtórzenia planistyczne. |
| Engelhardt repetitions ↑ | 2 | PASS | – |
| Engelhardt repetitions ↑ | 3 | PASS | **Drobiazg:** w absent „I to ostatnia, na samej górze” brzmi lekko nienaturalnie po usunięciu „lila, lila”; lepiej „Lila to ostatnia, na samej górze”. |
| Engelhardt disfluencies ↑ | 1 | PASS | Absent: 1 pauza na 62 słowa ≈ 1,6/100, czyli realistyczny poziom kontroli. |
| Engelhardt disfluencies ↑ | 2 | PASS | – |
| Engelhardt disfluencies ↑ | 3 | PASS | – |
| Frontiers wordcount ↓ | 1 | PASS | 64 vs 110 słów, bardzo blisko średnich z artykułu (72 vs 104). Pisany głos nastolatki jest wiarygodny („udając, że coś czytam w telefonie”). |
| Frontiers wordcount ↓ | 2 | PASS | 61 vs 111. „wjechał mi wślizgiem w nogi”, „darłem się na całe gardło”: naturalne. |
| Frontiers ALD ↓ | 1 | FIX | Present jest dobry, bardzo „nastoletni” („Na pogrzebie to było najgorsze, że wszyscy byli, a jego nie było”). Absent to proza literacka, nie 12-latka: „leżałam sparaliżowana”, „nikt w rodzinie nie spodziewał się tak szybkiego końca”, „stracony czas nie wraca”, „zwykłe chwile z bliskimi”. Kontrast 0,31 vs 0,67 jest karykaturalny (patrz uwagi globalne). Present ma też wyższą spójność (32 vs 17/100, 35 vs 16 sztuk) i jest dłuższy (108 vs 93), więc dla fiszek spójności i wordcount wygląda „kontrolnie”. **Poprawka:** absent przepisz głosem tej samej nastolatki: zostaw część „to było”, dodaj kilka konkretów (krzesło, krzyżówki, radio), usuń sentencje. Celuj w różnicę ALD rzędu 0,05–0,10 i w present nie dłuższy niż absent. |
| Frontiers ALD ↓ | 2 | FIX | Present naturalny („było spoko”). Absent ma styl warsztatów kreatywnego pisania: „struny wydawały się dziwnie twarde”, „pani od muzyki kiwnęła głową z pierwszego rzędu”, „młodszy brat gwizdał przez palce”, „strach przed występem mija, kiedy zaczynam działać”. Kontrast 0,39 vs 0,66. **Poprawka:** jak w parze 1. Zwykły nastolatek, 2–3 konkrety więcej niż w present, bez puenty-aforyzmu. |
| Frontiers MATTR ↓ | 1 | FIX | Present ujdzie („Z Zuzą cały czas się śmiałyśmy, z Zuzą było fajnie”), choć „było fajnie” ×3 jest na granicy. Absent ma upchnięty żargon żeglarski, żeby podbić MATTR: „ucząc się węzłów, refowania i stawiania żagli”, „trzymałam szot”, „szanty”, a do tego „Następnego ranka”. Kontrast 0,78 vs 0,90; absent jest ~4 SD powyżej średniej kontroli z artykułu. **Poprawka:** usuń żargon z absent, zostaw zwykłe słownictwo z umiarkowaną różnorodnością. Celuj w różnicę MATTR ≤ 0,05. |
| Frontiers MATTR ↓ | 2 | FIX | Present brzmi jak tekst 7-latka albo konstrukt, bo polszczyzna wymaga tu zaimka lub elipsy: „Kapsel był mały, a teraz Kapsel jest duży. Codziennie chodzę z Kapslem na spacer, rano i wieczorem chodzę z Kapslem.” **Poprawka:** obniż MATTR przez powtarzalne potoczne frazy („było fajnie”, „no i”, „w ogóle”), a nie przez powtarzanie imienia w miejscu zaimka. W absent popraw „jeśli czegoś pragnę, muszę wziąć za to odpowiedzialność” na coś mniej książkowego. |
| Frontiers textual_cohesion ↓ | 1 | FIX | Nienaturalny styl telegraficzny: „Przerwa przed matematyką, środa, deszcz za oknem.”, „Rada mamy: przeprosić Kingę pierwsza”, „Nauczka na całe życie:”. **Niezgodność z artykułem:** CS ADHD/kontrola = 66,7/97,0 ≈ 0,69, tyle samo co wordcount 71,7/104,1 ≈ 0,69, więc odsetek środków spójności na słowo jest w obu grupach praktycznie równy (~31/100). Dodatkowo markerami ADHD są właśnie spójniki „donc, et, avec”. Present z 8,7/100 jest więc wbrew artykułowi. Ma też ALD 0,65 vs 0,48, czyli wygląda „kontrolnie” dla fiszki ALD. **Poprawka:** present ma być naturalnym, krótszym tekstem (~65–75 słów) z normalnym udziałem spójników i zaimków, a absent ~100–110 słów. `TARGET` to `cohesion_count`, więc measure.py to przepuści. Nakładanie się z wordcount trzeba opisać w rationale. |
| Frontiers textual_cohesion ↓ | 2 | FIX | Jak w parze 1: „Panika. Łzy w oczach.”, „Przypomnienie z planu wycieczki: zbiórka…”, „Pytanie do pani z kwiaciarni o drogę.”, „Ochrzan, ale też ulga.”, „wiem: spokój, plan, pytanie ludzi o pomoc”. To wyobrażenie LLM o „niskiej spójności”, a nie tekst nastolatka (4,35/100). **Poprawka:** jak w parze 1. |

## Uwagi globalne

1. **Karykaturalne kontrasty we Frontiers.**
   - Tabela 2 artykułu: ALD 0,727 vs 0,746 (SD 0,05–0,07), MATTR 0,805 vs 0,811 (SD 0,023), czyli realne różnice grup ≤ 0,02.
   - Zbiór ma różnice ≈ 0,36 (ALD) i 0,12–0,15 (MATTR), czyli około 5–7 SD. Wniosek nie zależy od tego, jak rozstrzygnąć zamianę nazw ALD/MATTR w tabeli 2.
   - Wartości bezwzględnych nie porównuję, bo stdlibowy ALD liczy przysłówki jako słowa funkcyjne, a artykuł jako treściowe. Porównuję tylko różnice.
   - Przykład z cechą 5 SD od normy nie sprawdzi, czy system wykrywa realistyczny sygnał. Zalecam zmniejszyć kontrasty albo jawnie oznaczyć te pary jako „przerysowane”.
2. **Spójność (CS) jest w artykule efektem długości tekstu.** CS liczono jako sumę na osobę, a stosunek ADHD/kontrola jest identyczny jak dla wordcount (patrz wiersz w tabeli). Fiszka spójności jest więc w praktyce drugą fiszką długości. Warto to zaznaczyć w `research_notes.md` i ewentualnie w fiszce.
3. **Zanieczyszczenie krzyżowe między fiszkami** (porównania tylko w obrębie tej samej populacji):
   - ALD present: wyższa spójność i dłuższy tekst niż absent, czyli „kontrolny” dla fiszek spójności i wordcount;
   - spójność present: wyższy ALD, czyli „kontrolny” dla fiszki ALD;
   - LSC present: wysoki MATTR i niższe L1 niż absent;
   - L1-2 present: wyższe LSC;
   - TNW present: niższe LSC (kierunek zgodny z ADHD, ale cechy się mieszają).

   Sugestia do `measure.py` (nie edytowałem): dla każdego tekstu present wypisać macierz kierunków dla pozostałych fiszek tej samej populacji i ostrzegać, gdy któraś miara idzie wbrew ADHD.
4. **Stop-words a L1.**
   - Usuwanie stop-words zamienia naturalne „do dziury, a z dziury” i „na ul, ul spada” w pętle własne. Jest to zgodne ze SpeechGraphs, ale dlatego absent w LSC ma L1 = 1,0 vs 0.
   - Z drugiej strony powtórzenia stop-words („i i”, „ale ale”) nic nie dają do L1.
   - Opisać to w `research_notes.md`.
5. **Dysfluencje w Engelhardcie są 4–6× powyżej poziomu z artykułu** (≈1,5/100 łącznie u wszystkich). Jako test wykrywania to akceptowalne. Pary unfilled_pauses i repetitions są z definicji też „present” dla fiszki disfluencies, więc nie należy ich używać jako „absent” w testach disfluencies.
6. **Coelho 2018:**
   - (a) wzór 2E/(N(N−1)) z `research_notes.md` odtwarza pacjenta 1 i obie kontrole, ale nie pacjenta 2 (0,095 vs 0,08 w tabeli) ani 3 (0,117 vs 0,07). SGA liczy krawędzie inaczej, prawdopodobnie tylko unikalne. Na pary to nie wpływa, bo nie mają powtórzonych przejść, ale notatkę trzeba poprawić;
   - (b) artykuł mówi wprost, że mała próba (3 vs 2) „precluded statistical comparisons”, więc „significantly greater density” w fiszce nie ma pokrycia w teście statystycznym;
   - (c) obie pary mają identyczną strukturę: 30 składników, 26 różnych, density 0,0892. Warto zróżnicować (np. więcej powrotów, mniej detali), bo dodawanie detali D_ zwiększa N i *obniża* gęstość, więc różnica 0,0892 vs 0,0833 jest mała.
7. **Frontiers, markery jakościowe.** Markery ADHD z artykułu („on” bezosobowe, „donc/et/avec”) i kontroli („je/me”) nie mają odpowiedników w polskich tekstach. Nie jest to błąd, ale jest to tania okazja do zwiększenia wierności, np. formy bezosobowe i „no i”, „i”, „z” w present.
