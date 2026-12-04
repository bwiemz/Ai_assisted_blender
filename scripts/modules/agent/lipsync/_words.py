# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
English pronunciation data for ``lipsync.g2p``: the letter-to-sound rules and the common words
they get wrong or that are common enough to look up.

The rules are the US Naval Research Laboratory's (Elovitz, Johnson, McHugh and Shore, "Letter
-to-Sound Rules for Automatic Translation of English Text to Phonetics", 1976; a US Government
work), written in CMU dictionary phonemes. Each line is ``left|MATCH|right|phonemes``: the
letters ``MATCH`` say ``phonemes`` (none: silent) when the text before them fits ``left`` and the
text after fits ``right``. In the contexts:

* ``" "`` a word boundary, ``#`` one or more vowels, ``:`` zero or more consonants, ``^`` one
  consonant, ``.`` a voiced consonant (B D V G J L M N R W Z), ``+`` a front vowel (E I Y),
* ``%`` a suffix (-ER, -E, -ES, -ED, -ING, -ELY), ``&`` a sibilant (S C G Z X J CH SH),
* ``@`` a consonant that makes a following U long (T S R D L Z N J TH CH SH);

and a letter is itself. The first rule that fits wins.
"""

from __future__ import annotations

RULES = """
|A| |AH
 |ARE| |AA R
 |AR|O|AH R
|AR|#|EH R
^|AS|#|EY S
|A|WA|AH
|AW||AO
 :|ANY||EH N IY
|A|^+#|EY
#:|ALLY||AH L IY
 |AL|#|AH L
|AGAIN||AH G EH N
#:|AG|E|IH JH
|A|^+:#|AE
 :|A|^+ |EY
|A|^%|EY
 |ARR||AH R
|ARR||AE R
 :|AR| |AA R
|AR| |ER
|AR||AA R
|AIR||EH R
|AI||EY
|AY||EY
|AU||AO
#:|AL| |AH L
#:|ALS| |AH L Z
|ALK||AO K
|AL|^|AO L
 :|ABLE||EY B AH L
|ABLE||AH B AH L
|ANG|+|EY N JH
|A||AE
 |BE|^#|B IH
|BEING||B IY IH NG
 |BOTH| |B OW TH
 |BUS|#|B IH Z
|BUIL||B IH L
|B||B
 |CH|^|K
^E|CH||K
|CH||CH
 S|CI|#|S AY
|CI|A|SH
|CI|O|SH
|CI|EN|SH
|C|+|S
|CK||K
|COM|%|K AH M
|C||K
#:|DED| |D IH D
.E|D| |D
#:^E|D| |T
 |DE|^#|D IH
 |DO| |D UW
 |DOES||D AH Z
 |DOING||D UW IH NG
 |DOW||D AW
|DU|A|JH UW
|D||D
#:|E| |
 :|E| |IY
#|ED| |D
#:|E|D |
|EV|ER|EH V
|E|^%|IY
|ERI|#|IY R IY
|ERI||EH R IH
#:|ER|#|ER
|ER|#|EH R
|ER||ER
 |EVEN||IY V EH N
#:|E|W|
@|EW||UW
|EW||Y UW
|E|O|IY
#:&|ES| |IH Z
#:|E|S |
#:|ELY| |L IY
#:|EMENT||M EH N T
|EFUL||F AH L
#:^|EN| |AH N
#:^|ENS| |AH N Z
|EE||IY
|EARN||ER N
 |EAR|^|ER
|EAD||EH D
#:|EA| |IY AH
|EA|SU|EH
|EA||IY
|EIGH||EY
|EI||IY
 |EYE||AY
|EY||IY
|EU||Y UW
|E||EH
#:|FUL||F AH L
|FUL||F UH L
|F||F
|GIV||G IH V
 |G|I^|G
|GE|T|G EH
SU|GGES||G JH EH S
|GG||G
 B#|G||G
|G|+|JH
|GREAT||G R EY T
#|GH||
|G||G
 |HAV||HH AE V
 |HERE||HH IY R
 |HOUR||AW ER
|HOW||HH AW
|H|#|HH
|H||
 |IN||IH N
 |I| |AY
|IN|D|AY N
|IER||IY ER
#:R|IED||IY D
|IED| |AY D
|IEN||IY EH N
|IE|T|AY EH
 :|I|%|AY
|I|%|IY
|IE||IY
|I|^+:#|IH
|IR|#|AY R
|IZ|%|AY Z
|IS|%|AY Z
|I|D%|AY
+^|I|^+|IH
|I|T%|AY
#:^|I|^+|IH
|I|^+|AY
|IR||ER
|IGH||AY
|ILD||AY L D
|IGN| |AY N
|IGN|^|AY N
|IGN|%|AY N
|IQUE||IY K
|I||IH
|J||JH
 |K|N|
|K||K
|LO|C#|L OW
L|L||
#:^|L|%|AH L
|LEAD||L IY D
|L||L
|MOV||M UW V
|M||M
E|NG|+|N JH
|NG|R|NG G
|NG|#|NG G
|NGL|%|NG G AH L
|NG||NG
|NK||NG K
 |NOW| |N AW
|N||N
|OF| |AH V
|OROUGH||ER OW
#:|OR| |ER
#:|ORS| |ER Z
|OR||AO R
 |ONE||W AH N
|OW||OW
 |OVER||OW V ER
|OV||AH V
|O|^%|OW
|O|^EN|OW
|O|^I#|OW
|OL|D|OW L
|OUGHT||AO T
|OUGH||AH F
 |OU||AW
H|OU|S#|AW
|OUS||AH S
|OUR||AO R
|OULD||UH D
^|OU|^L|AH
|OUP||UW P
|OU||AW
|OY||OY
|OING||OW IH NG
|OI||OY
|OOR||AO R
|OOK||UH K
|OOD||UH D
|OO||UW
|O|E|OW
|O| |OW
|OA||OW
 |ONLY||OW N L IY
 |ONCE||W AH N S
C|O|N|AA
|O|NG|AO
 :^|O|N|AH
I|ON||AH N
#:|ON| |AH N
#^|ON||AH N
|O|ST |OW
|OF|^|AO F
|OTHER||AH DH ER
|OSS| |AO S
#:^|OM||AH M
|O||AA
|PH||F
|PEOP||P IY P
|POW||P AW
|PUT| |P UH T
|P||P
|QUAR||K W AO R
|QU||K W
|Q||K
 |RE|^#|R IY
|R||R
|SH||SH
|ST|LE |S
#|SION||ZH AH N
|SOME||S AH M
#|SUR|#|ZH ER
|SUR|#|SH ER
#|SU|#|ZH UW
#|SSU|#|SH UW
#|SED| |Z D
#|S|#|Z
|SAID||S EH D
^|SION||SH AH N
|S|S|
.|S| |Z
#:.E|S| |Z
#:^##|S| |Z
#:^#|S| |S
U|S| |S
 :#|S| |Z
 |SCH||S K
|S|C+|
#|SM||Z M
|S||S
 |THE| |DH AH
|TO| |T UW
|THAT| |DH AE T
 |THIS| |DH IH S
 |THEY||DH EY
 |THERE||DH EH R
|THER||DH ER
|THEIR||DH EH R
 |THAN| |DH AE N
 |THEM| |DH EH M
|THESE| |DH IY Z
 |THEN||DH EH N
|THROUGH||TH R UW
|THOSE||DH OW Z
|THOUGH| |DH OW
 |THUS||DH AH S
|TH||TH
#:|TED| |T IH D
S|TI|#N|CH
|TI|O|SH
|TI|A|SH
|TIEN||SH AH N
|TUR|#|CH ER
|TU|A|CH UW
 |TWO||T UW
|T||T
 |UN|I|Y UW N
 |UN||AH N
 |UPON||AH P AO N
@|UR|#|UH R
|UR|#|Y UH R
|UR||ER
|U|^ |AH
|U|^^|AH
|UY||AY
 G|U|#|
G|U|%|
G|U|#|W
#N|U||Y UW
@|U||UW
|U||Y UW
|VIEW||V Y UW
|V||V
 |WERE||W ER
|WA|S|W AA
|WA|T|W AA
|WHERE||W EH R
|WHAT||W AA T
|WHOL||HH OW L
|WHO||HH UW
|WH||W
|WAR||W AO R
|WOR|^|W ER
|WR||R
|W||W
|X||K S
|YOUNG||Y AH NG
 |YOU||Y UW
 |YES||Y EH S
 |Y||Y
#:^|Y| |IY
#:^|Y|I|IY
 :|Y| |AY
 :|Y|#|AY
 :|Y|^+:#|IH
 :|Y|^#|AY
|Y||IH
|Z||Z
"""

#: Common words, as the CMU dictionary says them (stress marks dropped): the most frequent
#: English words, the numbers and the usual contractions.
WORDS = """
a AH|about AH B AW T|above AH B AH V|after AE F T ER|again AH G EH N|against AH G EH N S T
ago AH G OW|air EH R|all AO L|almost AO L M OW S T|alone AH L OW N|along AH L AO NG
already AO L R EH D IY|also AO L S OW|always AO L W EY Z|am AE M|among AH M AH NG|an AE N
and AH N D|another AH N AH DH ER|any EH N IY|anyone EH N IY W AH N|anything EH N IY TH IH NG
are AA R|around ER AW N D|as AE Z|ask AE S K|at AE T|away AH W EY|back B AE K|bad B AE D
be B IY|became B IH K EY M|because B IH K AO Z|become B IH K AH M|been B IH N|before B IH F AO R
began B IH G AE N|begin B IH G IH N|behind B IH HH AY N D|being B IY IH NG|believe B IH L IY V
best B EH S T|better B EH T ER|between B IH T W IY N|big B IH G|body B AA D IY|book B UH K
both B OW TH|boy B OY|bring B R IH NG|brother B R AH DH ER|brought B R AO T|build B IH L D
business B IH Z N AH S|but B AH T|buy B AY|by B AY|call K AO L|came K EY M|can K AE N
cannot K AE N AA T|car K AA R|care K EH R|case K EY S|change CH EY N JH|child CH AY L D
children CH IH L D R AH N|city S IH T IY|come K AH M|coming K AH M IH NG|could K UH D
country K AH N T R IY|course K AO R S|cut K AH T|dark D AA R K|day D EY|dead D EH D
did D IH D|die D AY|different D IH F ER AH N T|do D UW|does D AH Z|doing D UW IH NG
done D AH N|door D AO R|down D AW N|during D UH R IH NG|each IY CH|early ER L IY|earth ER TH
eat IY T|else EH L S|end EH N D|enough IH N AH F|even IY V IH N|ever EH V ER|every EH V ER IY
everyone EH V R IY W AH N|everything EH V R IY TH IH NG|eye AY|eyes AY Z|face F EY S
fact F AE K T|family F AE M AH L IY|far F AA R|father F AA DH ER|feel F IY L|few F Y UW
find F AY N D|fire F AY ER|first F ER S T|follow F AA L OW|food F UW D|for F AO R
found F AW N D|four F AO R|friend F R EH N D|from F R AH M|full F UH L|game G EY M
gave G EY V|get G EH T|girl G ER L|give G IH V|go G OW|god G AA D|goes G OW Z|going G OW IH NG
gone G AO N|good G UH D|got G AA T|great G R EY T|group G R UW P|guess G EH S|had HH AE D
half HH AE F|hand HH AE N D|happen HH AE P AH N|happy HH AE P IY|hard HH AA R D|has HH AE Z
have HH AE V|he HH IY|head HH EH D|hear HH IY R|heard HH ER D|heart HH AA R T|hello HH AH L OW
help HH EH L P|her HH ER|here HH IY R|hey HH EY|hi HH AY|high HH AY|him HH IH M|his HH IH Z
hold HH OW L D|home HH OW M|hour AW ER|house HH AW S|how HH AW|however HH AW EH V ER
i AY|idea AY D IY AH|if IH F|important IH M P AO R T AH N T|in IH N|inside IH N S AY D
into IH N T UW|is IH Z|it IH T|its IH T S|just JH AH S T|keep K IY P|kill K IH L|kind K AY N D
king K IH NG|knew N UW|know N OW|known N OW N|last L AE S T|late L EY T|later L EY T ER
learn L ER N|least L IY S T|leave L IY V|left L EH F T|less L EH S|let L EH T|life L AY F
light L AY T|like L AY K|little L IH T AH L|live L IH V|long L AO NG|look L UH K|lose L UW Z
lost L AO S T|lot L AA T|love L AH V|made M EY D|make M EY K|man M AE N|many M EH N IY
may M EY|maybe M EY B IY|me M IY|mean M IY N|men M EH N|might M AY T|mind M AY N D
minute M IH N AH T|moment M OW M AH N T|money M AH N IY|more M AO R|morning M AO R N IH NG
most M OW S T|mother M AH DH ER|move M UW V|much M AH CH|must M AH S T|my M AY|myself M AY S EH L F
name N EY M|need N IY D|never N EH V ER|new N UW|next N EH K S T|night N AY T|no N OW
nothing N AH TH IH NG|now N AW|number N AH M B ER|of AH V|off AO F|often AO F AH N|oh OW
okay OW K EY|old OW L D|on AA N|once W AH N S|one W AH N|only OW N L IY|open OW P AH N
or AO R|other AH DH ER|others AH DH ER Z|our AW ER|out AW T|over OW V ER|own OW N
part P AA R T|people P IY P AH L|person P ER S AH N|place P L EY S|play P L EY|please P L IY Z
point P OY N T|power P AW ER|put P UH T|question K W EH S CH AH N|quite K W AY T
read R IY D|ready R EH D IY|really R IH L IY|reason R IY Z AH N|remember R IH M EH M B ER
right R AY T|room R UW M|run R AH N|said S EH D|same S EY M|saw S AO|say S EY|says S EH Z
school S K UW L|see S IY|seem S IY M|seen S IY N|set S EH T|she SH IY|should SH UH D
show SH OW|side S AY D|since S IH N S|small S M AO L|so S OW|some S AH M|someone S AH M W AH N
something S AH M TH IH NG|sometimes S AH M T AY M Z|soon S UW N|sorry S AA R IY|speak S P IY K
stand S T AE N D|start S T AA R T|stay S T EY|still S T IH L|stop S T AA P|story S T AO R IY
such S AH CH|sure SH UH R|take T EY K|talk T AO K|tell T EH L|than DH AE N|thank TH AE NG K
thanks TH AE NG K S|that DH AE T|the DH AH|their DH EH R|them DH EH M|then DH EH N
there DH EH R|these DH IY Z|they DH EY|thing TH IH NG|things TH IH NG Z|think TH IH NG K
this DH IH S|those DH OW Z|though DH OW|thought TH AO T|through TH R UW|time T AY M|to T UW
today T AH D EY|together T AH G EH DH ER|told T OW L D|tomorrow T AH M AA R OW
tonight T AH N AY T|too T UW|took T UH K|toward T AH W AO R D|true T R UW|try T R AY
turn T ER N|two T UW|under AH N D ER|understand AH N D ER S T AE N D|until AH N T IH L|up AH P
upon AH P AA N|us AH S|use Y UW S|used Y UW Z D|using Y UW Z IH NG|very V EH R IY|wait W EY T|walk W AO K|want W AA N T
war W AO R|was W AA Z|watch W AA CH|water W AO T ER|way W EY|we W IY|well W EH L|went W EH N T
were W ER|what W AH T|when W EH N|where W EH R|which W IH CH|while W AY L|who HH UW
whole HH OW L|why W AY|will W IH L|with W IH DH|without W IH DH AW T|woman W UH M AH N
women W IH M AH N|word W ER D|work W ER K|world W ER L D|would W UH D|write R AY T
yeah Y AE|year Y IH R|years Y IH R Z|yes Y EH S|yet Y EH T|you Y UW|young Y AH NG|your Y AO R
yourself Y ER S EH L F
zero Z IH R OW|three TH R IY|five F AY V|six S IH K S|seven S EH V AH N|eight EY T|nine N AY N
ten T EH N|eleven IH L EH V AH N|twelve T W EH L V|thirteen TH ER T IY N|fourteen F AO R T IY N
fifteen F IH F T IY N|sixteen S IH K S T IY N|seventeen S EH V AH N T IY N|eighteen EY T IY N
nineteen N AY N T IY N|twenty T W EH N T IY|thirty TH ER D IY|forty F AO R T IY|fifty F IH F T IY
sixty S IH K S T IY|seventy S EH V AH N T IY|eighty EY T IY|ninety N AY N T IY
hundred HH AH N D R AH D|thousand TH AW Z AH N D|million M IH L Y AH N|billion B IH L Y AH N
point P OY N T|second S EH K AH N D|third TH ER D
i'm AY M|i've AY V|i'll AY L|i'd AY D|you're Y UH R|you've Y UW V|you'll Y UW L|he's HH IY Z
she's SH IY Z|it's IH T S|we're W IY R|we've W IY V|we'll W IY L|they're DH EH R|they've DH EY V
that's DH AE T S|there's DH EH R Z|here's HH IY R Z|what's W AH T S|let's L EH T S
don't D OW N T|doesn't D AH Z AH N T|didn't D IH D AH N T|isn't IH Z AH N T|aren't AA R AH N T
wasn't W AA Z AH N T|weren't W ER AH N T|can't K AE N T|couldn't K UH D AH N T
won't W OW N T|wouldn't W UH D AH N T|shouldn't SH UH D AH N T|haven't HH AE V AH N T
"""
