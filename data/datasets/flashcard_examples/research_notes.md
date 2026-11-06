# Notatki z researchu: jak wygląda spontaniczna mowa i zadania z artykułów

Cel: przykłady wypowiedzi (z cechą / bez cechy) dla 12 fiszek mają brzmieć jak prawdziwe transkrypcje, a nie jak tekst z LLM.
Poniżej: źródła (z zaznaczeniem, które faktycznie otworzyłem, a które widziałem tylko w wynikach wyszukiwania), co z nich wynika, oraz reguły stylu użyte w `examples.jsonl`.

## 1. Źródła

### Mowa polska, korpusy, konwencje transkrypcji (otwarte)
- SpokesBiz – otwarty korpus polszczyzny konwersacyjnej (arXiv 2312.12364): https://arxiv.org/html/2312.12364v1
  transkrypcje ręcznie poprawione, z interpunkcją i wielkimi literami, wg wytycznych DiaBiz; samych wytycznych w artykule brak.
- Grochola-Szczepanek H. (2021), „Od nagrania do korpusu…”, Studia Linguistica 16: https://studialinguistica.uken.krakow.pl/article/download/9006/8211/28742
  korpus gwarowy (ELAN); potwierdza tylko ogólną praktykę: zapis ortograficzny, bez redakcji.
- Pavlíček T. W. (2022), „Historia mówiona – zasady transkrypcji wywiadu” (polsko-czeskie zasady): https://entanglements.ihpan.edu.pl/wp-content/uploads/2024/04/Zasady-transkrypcji-wywiadow-TWP2022.pdf
  konkretne reguły: transkrypcja surowa, bez redagowania; zdania niedokończone kończy się wielokropkiem („Ja myślę...”); krótkie zastanowienie „[...]”; cisza i jej długość są ważne („[cisza]”); komunikaty niewerbalne w nawiasach kwadratowych („[śmiech]”, „[wahanie]”).

### Widziane tylko we fragmentach wyników wyszukiwania (nie otwierałem pełnego tekstu)
- Spokes – wyszukiwarka korpusu polszczyzny konwersacyjnej (PELCRA, UŁ): https://wiki.clarin-pl.eu/pl/nlpapplications/list/spokes
  wg opisu ok. 8,5 mln słów, 1 594 transkrypcje głównie nieformalnych rozmów, zsynchronizowane z nagraniem. Konwencji zapisu wahań i pauz opis nie podaje.
- „The Benefits of a Jeffersonian Transcript”, Frontiers in Communication (2022): https://www.frontiersin.org/journals/communication/articles/10.3389/fcomm.2022.779434/pdf
  konwencja Jeffersona: pauzy mierzone w sekundach „(0.2)”, fałszywe starty, wdechy. Mikropauzę „(.)” znam z tej samej konwencji (potwierdza ją też polski snippet o zapisie transkrypcji).
- Majewska-Tworek A., Zaśko-Zielińska M., opis leksykograficzny „no” i „właśnie” na podstawie korpusów polszczyzny mówionej: https://digilab.uwr.edu.pl/en/dlibra/publication/54410
  „no” i „właśnie” to typowe jednostki polszczyzny mówionej.
- Osobny, nieprzypisany fragment wyniku wyszukiwania o polskich pauzach wypełnionych: pauzę wypełnia się m.in. wydłużeniem końcówki, powtórzeniem słowa lub frazy, słowami „retardacyjnymi” („prawda”, „no”, „tak”) i dźwiękami pozajęzykowymi (cmoknięcie, chrząknięcie). Nie wiem, z którego artykułu pochodzi.

### Zadania eksperymentalne (artykuły w `data/cleaned/`)
- Coelho i in. 2018 (`data/cleaned/coelho_et_al_2018.md`), osoby starsze z ADHD, 3 vs 2 osoby, 59–64 lata. Książka obrazkowa bez słów „Frog, where are you?” (Mayer), 24 obrazki. Instrukcja: „Here is a picture book… look at each page, and then tell me the story… pretending that I don't know it”; badany ma książkę przed sobą.
  Graf: węzeł = składnik fabuły (narrative nucleus), krawędź = przejście między kolejnymi składnikami. W tabeli 1 krawędzie = liczba składników − 1, a gęstość ≈ 2E/(N(N−1)), np. pacjent 1: 2·34/(27·26) ≈ 0,097 (w tabeli 0,09).
  **Uwaga recenzenta:** ten wzór pasuje do pacjenta 1 i obu kontroli, ale nie do pacjentów 2 i 3 (wychodzi 0,095 i 0,117, w tabeli 0,08 i 0,07). SpeechGraphs liczy więc krawędzie inaczej, prawdopodobnie tylko unikalne. Nasze sekwencje nie mają powtórzonych przejść, więc wynik par od tego nie zależy, ale wzoru nie należy uznawać za odtworzenie SGA.
  **Brak testu statystycznego:** próba 3 vs 2 osoby, a artykuł sam pisze, że mała próba „precluded statistical comparisons”. Sformułowanie fiszki „significantly greater density” nie ma więc pokrycia w teście statystycznym.
  Opis jakościowy: narracje ADHD „convoluted… poorly organized, redundant, more descriptive than narrative, too many details and some embellishment”; u kontroli „sequential, with no or little recursiveness”.
- Coelho i in. 2021 (`data/cleaned/coelho_et_al_2021.md`), 58 dorosłych (średnio 26 lat, 17 lat edukacji), ta sama książka i instrukcja. Graf słów (SpeechGraphs): węzeł = słowo (bez lematyzacji), krawędź = następstwo słów, stop-words usunięte. Okna po 30 słów z 50% nakładaniem.
  - L1 = pętle jednego węzła (bezpośrednie powtórzenie tego samego słowa).
  - LSC = największa silnie spójna składowa (powroty do słów na większym dystansie).
  - TNW = łączna liczba słów.
- CHILDES Frog Story Corpora: https://talkbank.org/childes/access/Frogs/0docs/0frogs.html
  standardowe epizody: słoik w sypialni → ucieczka w nocy → pies wypada przez okno → las: ul, gryzoń w norze, sowa w dziupli → jeleń zrzuca ich do stawu → za kłodą rodzina żab. Dla dorosłych: minimalne wtrącenia badacza („mhm”, „coś jeszcze?”). Wersji polskiej w CHILDES nie znalazłem.
- Engelhardt i in. 2011 (`data/cleaned/engelhardt_et_al_2011.md`), dorośli 18–35 lat. Opis sieci kolorowych kropek tak, żeby ktoś inny mógł ją narysować. Start od kropki nad strzałką, potem czerwona kropka jako rozwidlenie, a od niej dwie gałęzie (3 i 5 kropek, liniowe albo z dalszym wyborem). Kropki nazywa się kolorem („the yellow dot”). 34 próby, średnio 2137 vs 1666 słów (ADHD vs kontrola), czyli ok. 63 vs 49 słów na sieć.
  Kodowanie:
  - pauza cicha = cisza > 1 s między połączonymi kropkami (nie przy powrocie do rozwidlenia);
  - powtórzenie = niezamierzone powtórzenie słowa lub ciągu („The… the red dot”);
  - naprawa = przerwanie i nowy start („Go up… go down at the green dot”);
  - pauzy wypełnione: um/uh/er.
  Wskaźniki liczono na słowo. Ogólnie ok. 1,5 dysfluencji na 100 słów. Pauzy wypełnione i naprawy NIE różniły grup.
- Barrios i in. 2025, Frontiers (`data/cleaned/frontiers_2025.md`), nastolatki 12–18 lat, Self-Defining Memories. Ważne: wspomnienia były PISANE ręcznie (po francusku), potem przepisane z poprawą ortografii, a nie mówione. Każde wspomnienie to jedno zdanie podsumowania plus opis „żeby wyobrażony przyjaciel zobaczył i poczuł to, co ja”, z wydarzenia sprzed co najmniej roku.
  - Średnio 72 słowa (ADHD) vs 104 (kontrola).
  - ALD = udział słów treściowych (rzeczowniki, czasowniki, przymiotniki, przysłówki), liczony w segmentach.
  - MATTR = TTR w oknie 50 tokenów.
  - Spójność = liczba zaimków, przysłówków, określników i spójników współrzędnych, liczona na osobę (3 teksty), więc zależy od długości. CS ADHD/kontrola = 66,7/97,0 ≈ 0,69, tyle samo co wordcount 71,7/104,1 ≈ 0,69, więc udział środków spójności na słowo jest w obu grupach praktycznie równy. Fiszka spójności to w praktyce druga fiszka długości. Dlatego pary spójności mają krótszy tekst „z cechą” (~70 słów) z normalnym udziałem spójników, a nie styl telegraficzny, i pokrywają się z parami wordcount.
  - Uwaga: w tabeli 2 i nagłówkach Results nazwy ALD i MATTR są zamienione. Trzymam się sekcji Methods.
  - Markery ADHD: bezosobowe „on” plus spójniki „donc”, „et”, „avec”. Kontrola: „je/me”.
- Szydlik Z. (2026), praca magisterska UW „Tworzenie dłuższych wypowiedzi przez osoby z ADHD i ASD”: https://repozytorium.uw.edu.pl//entities/publication/64368f3d-d085-4026-a7b1-dbe06e88e4ae
  dorośli 18–30 lat, historyjka obrazkowa i streszczenie animacji. Osoby z ADHD znacznie częściej komentują wydarzenia i robią dygresje, a kontrola trzyma się fabuły. To jedyne polskie źródło o narracjach dorosłych z ADHD, jakie znalazłem; pełny tekst jest zamknięty.

### Czego nie udało się zdobyć
- oficjalnych zasad transkrypcji podkorpusu mówionego NKJP i konwencji Spokes (nie ma ich w otwartych opisach);
- jakichkolwiek opublikowanych polskich transkrypcji ADHD vs kontrola. Artykuł Szabelskiej (Logopedia 49/2, 2020) o narracjach dzieci z ADHD zwrócił 403, a praca Szydlik jest zamknięta;
- przykładowych transkrypcji z zadania sieci kropek (Levelt 1982 nie jest dostępny online).

Konwencje poniżej są więc moją syntezą: Pavlíček 2022 + Jefferson + własna znajomość polszczyzny mówionej. Nie przypisuję ich NKJP ani Spokesowi.

## 2. Reguły stylu stosowane w zbiorze

Notacja (jedna dla całego zbioru, parsowana przez `measure.py`):

| zjawisko | zapis | liczone jako |
|---|---|---|
| pauza wypełniona | `yyy`, `eee`, `mmm`, `mhm` | filled pause; NIE wchodzi do liczby słów |
| mikropauza / krótkie zawahanie < 1 s | `(.)` | nic |
| pauza cicha mierzona | `(1,4 s)` | unfilled pause, jeśli ≥ 1 s |
| urwanie, niedokończone zdanie | `...` | nic (koniec frazy) |
| ucięte słowo | `czer-` | fragment (naprawa), nie słowo |
| komentarz niewerbalny | `[śmiech]` | ignorowane |

Cechy mowy spontanicznej, które celowo wprowadzam:
- **Partykuły i znaczniki dyskursu.**
  - „no”, „no i”, „no to”, „dobra”, „okej”, „w sumie”, „w ogóle”, „jakby”, „tak jakby”, „w sensie”, „znaczy”, „chyba”, „coś”, „jakiś”, „wiesz”, „nie?” jako pytanie-dopowiedzenie.
  - Osoby starsze: „proszę pani”, „widzi pani”, „o, tu”, „no i ten”.
- **Deiksa przy książce:** „tu jest”, „o, tutaj”, „tu widać”. Badany patrzy na obrazki.
- **Szyk i składnia potoczna.**
  - Zdania wielokrotnie łączone przez „i… i potem”.
  - Elipsy („Rano patrzą, pusto.”), czas teraźniejszy narracyjny przeplatany z przeszłym.
  - Autopoprawki („ul spada, i pszczoły… nie, najpierw chłopiec wchodzi na drzewo”).
- **Słownictwo zwykłe, nie książkowe.**
  - „wyłazi”, „łeb”, „w drobny mak”, „bęc”, „dzieciak”, „młody”.
  - Bez „następnie”, „ostatecznie” czy „zdumiony” u osób, które tak nie mówią.
  - Bez równoległej, symetrycznej budowy zdań.
- **Pary nie są kopiami** w zadaniach narracyjnych (Coelho, Frontiers). Tekst „bez cechy” to osobna wypowiedź o tych samych zdarzeniach, a nie tekst „z cechą” z wyciętą cechą. Zmienia się szyk, kolejność drobnych szczegółów i miejsce wypełniaczy.
- **Wyjątek: Engelhardt (pauzy, powtórzenia, dysfluencje).** Te pary są celowo prawie identyczne i różnią się tylko pauzami lub powtórzeniami, z drobnymi zmianami na początku i końcu. Opis sieci kropek to zadanie bardzo schematyczne: dwie płynne osoby opisują tę samą sieć niemal tymi samymi słowami. Do tego test ma być minimalnym kontrastem. W parach `words_produced` teksty są różne.
- **Populacja.**
  - Coelho 2018: osoba 59–64 lata, trochę „gawędziarska”.
  - Coelho 2021 i Engelhardt: młody dorosły (wykształcony, potoczny).
  - Frontiers: nastolatek 12–18 lat. Tekst PISANY (zgodnie z zadaniem SDM), więc bez „yyy” i bez pauz, ale potocznie („mega”, „w sumie”, „serio”), z jednozdaniowym podsumowaniem na początku. Ortografia poprawna, bo w badaniu była poprawiana.
- **Natężenie cech w granicach realizmu.**
  - Engelhardt: kontrola ok. 0–2 dysfluencji na 100 słów, tekst „z cechą” kilka. Pauzy wypełnione mniej więcej równe w parze, bo w badaniu nie różniły grup.
  - Coelho 2021 L1: powtórzenia typu „szuka, szuka”, „i i”, „pszczoły pszczoły”, a nie mechaniczne podwajanie każdego słowa.

## 3. Jak liczę miary (`measure.py`, tylko biblioteka standardowa)

Teksty edytuje się w `pairs.toml`. `measure.py` liczy miary i zapisuje `examples.jsonl`. Skrypt kończy się błędem, jeśli któraś para nie różni się w kierunku fiszki albo jeśli tekst jest za krótki: poniżej 100 słów dla MATTR, L1, TNW, LSC i density, a poniżej 60 dla pozostałych miar.

- **Słowa:** tokeny alfabetyczne po usunięciu wypełniaczy, znaczników pauz, komentarzy w `[]` i uciętych fragmentów.
- **L1 / LSC (jak SpeechGraphs):**
  - z tokenów usuwam polską listę stop-words (przyimki, spójniki, zaimki, partykuły, posiłkowe „być”, przysłówki zaimkowe);
  - bez lematyzacji (jak w artykule), więc formy fleksyjne to osobne węzły;
  - okna po 30 słów z krokiem 15; w każdym oknie liczę graf skierowany kolejnych słów;
  - L1 = liczba pętli własnych, LSC = rozmiar największej SCC (Tarjan); wynik to średnia po oknach.
- **Gęstość 2018:** liczona z ręcznej adnotacji sekwencji składników fabuły (`plot`), a nie z tekstu.
  - N = różne składniki, E = liczba składników − 1 (jak w tabeli 1 artykułu);
  - density = 2E/(N(N−1)); inefficiency = liczba składników − N.
- **Pauzy ciche:** znaczniki `(x s)` z x ≥ 1, na 100 słów.
- **Powtórzenia:** bezpośrednie powtórzenie słowa lub dwuwyrazowego ciągu po usunięciu wypełniaczy i pauz („ten (1,2 s) ten” = 1), na 100 słów.
- **Dysfluencje** (fiszka Engelhardt) = (pauzy ciche + powtórzenia) na 100 słów. Pauzy wypełnione raportuję osobno.
- **MATTR(50):** na wszystkich słowach, małe litery.
- **ALD:** udział słów spoza listy funkcyjnej, liczony w segmentach po 50 słów i uśredniony. To przybliżenie, bez tagera POS: przysłówki zaimkowe i stopnia („tam”, „potem”, „bardzo”) liczę jako funkcyjne.
- **Spójność:** liczba (i udział na 100 słów) zaimków (w tym „się”, „który”, „co”), określników (ten/taki/mój/jakiś/każdy/cały…), częstych przysłówków (potem, wtedy, tam, już, jeszcze, też, bardzo…) oraz spójników współrzędnych (i, a, ale, albo, lub, czy, oraz, więc, ani). To przybliżenie kategorii UD.

## 4. Po recenzji (runda 2): ograniczenia i przecieki między fiszkami

- **Stop-words a L1.**
  - L1 liczę po usunięciu stop-words, jak w SpeechGraphs. Powtórzenia słów funkcyjnych („i i”, „ale ale”) nic więc nie dają do L1; teksty L1 opierają się na powtórzeniach słów treściowych („szuka, szuka”, „rogi, rogi”), ok. 4–5 na 130 słów.
  - Z drugiej strony usunięcie stop-words zamienia naturalne „na ul, ul spada” w pętlę własną. Dlatego teksty kontrolne mogą mieć L1 > 0.
- **LSC.** Niskie LSC uzyskuję dygresjami, urwanymi wątkami i przeskokami (jak w parach TNW), bez rotacji synonimów. Bohaterowie nazywają się zwyczajnie („chłopak”, „pies”). Mechanicznie niskie LSC i tak idzie w parze z nieco wyższym MATTR.
- **Frontiers ALD i MATTR: różnice wciąż większe niż w artykule.**
  - W artykule różnice średnich grup to ≤ 0,02 (SD 0,02–0,07). W zbiorze:
    - ALD: ok. 0,11 (0,34 vs 0,45; 0,41 vs 0,52);
    - MATTR: ok. 0,07 (0,83 vs 0,91; 0,84 vs 0,90).
  - Zmniejszyłem je z ~0,36 i ~0,13. Dalsze zbliżanie dawałoby pary nierozróżnialne na pojedynczym tekście. Traktuj je jako **wyraźne, ale nie skrajne** przykłady.
  - Bezwzględne wartości ALD nie są porównywalne z artykułem, bo przysłówki zaimkowe liczę jako funkcyjne.
- **Engelhardt.** Teksty „present” z par unfilled_pauses i repetitions mają z definicji podwyższone dysfluencje. Nie używać ich jako „absent” w testach fiszki disfluencies. Natężenie dysfluencji (4–10/100 słów) jest kilka razy wyższe niż średnia z artykułu (~1,5/100).
- **Macierz krzyżowa.** `measure.py` wypisuje dla każdej pary Coelho 2021 i Frontiers wartości pozostałych fiszek tej samej populacji i oznacza `LEAK`, gdy tekst „present” wygląda na kontrolny dla innej fiszki. Pozostałe przecieki, których nie da się sensownie usunąć:
  - **TNW 1–2** (pary PASS, nieruszane): L1 0,22/0,11 vs 0,33, bo dygresje rozrzedzają przypadkowe pętle typu „ul, ul”. Różnice są marginalne.
  - **wordcount 1–2** (PASS): krótszy tekst ma wyższe MATTR (0,87/0,92 vs 0,85/0,88), bo przy < 100 słowach okna 50 są mniej „nasycone”. To nieodłączny artefakt długości.
  - **ALD 1:** spójność 32 vs 28. Niski ALD oznacza więcej słów funkcyjnych, w tym zaimków i spójników, a więc więcej środków spójności.
  - **textual_cohesion 1:** ALD 0,50 vs 0,48 i MATTR 0,89 vs 0,88. Krótszy tekst o normalnym udziale spójników ma minimalnie wyższe ALD i MATTR. Różnice są w granicach szumu.

## 5. Wersja pisana (decyzja użytkownika, 2026-10-14)

Analizowane wejście to zwykły tekst pisany (notatka, wiadomość, krótka historyjka), a nie transkrypcja mowy. Ta sekcja **zastępuje** konwencje notacji z sekcji 2. W tekstach nie ma już żadnych wypełniaczy, znaczników pauz ani wielokropków-wahań. `measure.py` sprawdza to przy każdym uruchomieniu i kończy się błędem, jeśli coś znajdzie.

Co się zmieniło:
- **Usunięte z tekstów:**
  - wypełniacze `yyy`, `eee`, `mmm`, `Mhm`;
  - znaczniki `(.)` i `(1,4 s)`;
  - wahania „...”, zamienione na przecinek albo na pisemną autopoprawkę („I pies z oknem, znaczy z okna wypadł”, „i pszczoły, a nie, najpierw chłopiec”);
  - deiksa kierowana do badacza („proszę pani”), a „o, tu widać” zamieniłem na „na obrazku widać”.
- **Zadania przeformułowane na pisemne:**
  - Coelho: „Napisz historyjkę na podstawie książki obrazkowej…”;
  - Engelhardt: „Pisemny opis sieci kolorowych kropek…”;
  - Frontiers było już pisane; sprawdziłem tylko, czy nie zostały resztki notacji.
- **Pole `modality`** w każdym rekordzie: `written` (50 rekordów) albo `speech` (6 rekordów: pary unfilled_pauses).

Jak cechy mowy przełożyłem na pismo:

| cecha (fiszka) | w mowie | w piśmie |
|---|---|---|
| L1 (Coelho 2021) | bezpośrednie powtórzenie słowa | powtórzenie słowa treściowego, jakie zdarza się w szybkim, nieredagowanym pisaniu („szuka, szuka”, „rogi, rogi”) |
| repetitions (Engelhardt) | „the… the red dot” | literówkowe/pośpieszne powtórzenie („do do czerwonej”, „w dół, w dół”, „do tej, do tej”) |
| disfluencies (Engelhardt) | pauzy ciche + powtórzenia | powtórzenia + pisemne autopoprawki („w prawo, znaczy w lewo”, „a nie, najpierw do żółtej”, „do granatowej, sorry, ciemnoniebieskiej”). Licznik `repairs` szuka markerów: „, znaczy”, „a nie,”, „sorry”, „tfu”, „czekaj”, „poprawka”. disfluencies_per100 = (powtórzenia + poprawki [+ pauzy ciche w mowie]) / 100 słów |
| unfilled_pauses (Engelhardt) | cisza > 1 s między połączonymi kropkami | **brak odpowiednika** – pary zostają jako `modality: speech`; tekst bez notacji, a pauzy są w adnotacji `pause_annotation` (fraza-kotwica + sekundy), z której liczy się metryka |
| filled pauses | yyy/eee | usunięte bez zamiennika (w artykule i tak nie różniły grup) |

Metryki pauz wypełnionych zniknęły ze wszystkich rekordów. `unfilled_pauses*` występują tylko w rekordach `speech`.

**Fiszki wyłącznie mówione:** `unfilled_pauses` (Engelhardt 2011). W piśmie ta fiszka nie ma sensu i nie należy jej stosować do tekstu pisanego. Pozostałe 11 fiszek działa na tekście pisanym, ale z zastrzeżeniami:
- **Engelhardt repetitions i disfluencies:** w piśmie powtórzenia i poprawki są znacznie rzadsze niż w mowie, bo piszący je zwykle kasuje. Przykłady „z cechą” odpowiadają tekstowi pisanemu w pośpiechu i niepoprawianemu (np. czat, notatka).
- **Coelho 2018/2021:** oryginalnie narracja ustna. Wersja pisana zachowuje mechanizm (powroty do zdarzeń, powtórzenia, dygresje), ale wartości z artykułów nie przenoszą się 1:1.

**Możliwy pisemny zamiennik pauz (opcja, NIEużyta):** w badaniach pisania używa się rejestracji naciśnięć klawiszy (keystroke logging). Pauza między naciśnięciami dłuższa niż ok. 1–2 s w środku frazy to pisemny odpowiednik cichej pauzy planistycznej. Wymagałoby to danych z procesu pisania, a nie samego gotowego tekstu, więc nie da się tego odczytać z `examples.jsonl`. Engelhardt 2011 bada wyłącznie mowę, więc ten zamiennik nie ma oparcia w artykule. Nie używam też wielokropka jako zamiennika: ten właśnie zapis model brał za objaw.
