WORDLISTS_VERSION = "1"  # bump when a list changes (part of the norm hash)

FUNCTION_WORDS = set(
    """
w we z ze na do od o po za przed pod nad przez przy u dla bez między ku obok koło około zamiast
według oprócz wśród spod znad zza sprzed poza ponad
i a ale albo lub czy ani oraz lecz więc bo że żeby aby gdy kiedy jak jeśli jeżeli choć chociaż
gdyby skoro nie się tak no już jeszcze też także tylko nawet chyba może niech by bym byś właśnie
jednak przecież sobie aż niby jakby
ja mnie mi mną ty ciebie cię tobie ci tobą on go jego niego jemu mu nim ona jej niej ją nią
ono je oni one ich nich im nimi my nas nam nami wy was wam wami
ten ta to te tego tej tym temu tę tą tych tymi taki taka takie takiego takiej takim takich
takimi tamten tamta tamto mój moja moje mojego mojej moim moich mojemu moją moimi
swój swoja swoje swojego swojej swoim swoich swoją nasz nasza nasze naszego naszej naszym
naszych wasz jakiś jakaś jakieś jakiegoś jakiejś jakimś jakichś który która które którego
której którym których którą co czego czemu czym kto kogo komu kim coś czegoś ktoś kogoś
każdy każda każde wszystko wszyscy wszystkie wszystkich cały cała całe całej całą całym
tam tu tutaj wtedy potem później teraz gdzie stąd stamtąd tędy dlatego zawsze nigdy znowu
znów trochę bardzo
jest są był była było byli były być będzie będą byłem byłam jestem jesteś jesteśmy
""".split()
)
COHESIVE = set(
    """
ja mnie mi mną ty ciebie cię tobie ci tobą on go jego niego jemu mu nim ona jej niej ją nią
ono je oni one ich nich im nimi my nas nam nami wy was wam wami się sobie
który która które którego której którym których którą co czego czemu czym kto kogo komu kim
coś czegoś ktoś kogoś
ten ta to te tego tej tym temu tę tą tych tymi taki taka takie takiego takiej takim takich
takimi tamten tamta tamto mój moja moje mojego mojej moim moich mojemu moją moimi
swój swoja swoje swojego swojej swoim swoich swoją nasz nasza nasze naszego naszej naszym
naszych jakiś jakaś jakieś jakiegoś jakiejś jakimś jakichś każdy każda każde wszystko
wszyscy wszystkie wszystkich cały cała całe całej całą całym
tam tu tutaj wtedy potem później teraz już jeszcze też także znowu znów bardzo trochę tak
dlatego zawsze nigdy stamtąd
i a ale albo lub czy oraz lecz ani więc
""".split()
)

SPEECH_ONLY = (
    "unfilled pauses",
    "silent pauses",
    "filled pauses",
    "pauses",
    "pause duration",
    "speech rate",
    "articulation rate",
)
NEEDS_ANNOTATION = ("density index", "plot density")
