"""
kido_text.py
============
Text processing for the children's reflections:
lower-casing, cleaning, tokenisation, stop-word removal, stemming, and the
masking of words that NAME the emotion (for the leakage check).

Reflections exist in Turkish (original) and English (translation).
Stemming uses the Snowball stemmers (`pip install snowballstemmer`), which
support both languages; without the package, tokens are left unstemmed.
"""

from __future__ import annotations

import re

try:
    import snowballstemmer
    _STEMMERS = {"en": snowballstemmer.stemmer("english"), "tr": snowballstemmer.stemmer("turkish")}
except ImportError:                                        # graceful fallback
    _STEMMERS = {}

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TURKISH_STOP_WORDS = set("""
acaba ama ancak artık aslında az bana bazen bazı belki ben beni benim beri bile bir birçok biri birkaç
birşey biz bize bizi bizim bu buna bunda bundan bunu bunun burada çok çünkü da daha dahi de defa diye
diğer en gibi göre hem hep hepsi her hiç için ile ise işte kadar ki kim kimse mı mi mu mü nasıl ne neden
nerede niye o olan olarak oldu olduğu olsun on ona onda ondan onlar onları onu onun orada öyle sanki
sen seni senin siz şey şu tüm ve veya ya yani yine
""".split())
STOP_WORDS = {"en": set(ENGLISH_STOP_WORDS), "tr": TURKISH_STOP_WORDS}

# Words that directly NAME the emotion (or crying/smiling). Masking them tests
# whether a model understands the story or just spots "happy"/"sad".
EMOTION_WORDS = {
    "en": r"\b(?:happ(?:y|ier|iest|iness|ily)|unhapp\w*|sad\w*|glad\w*|joy\w*|upset\w*|cheerful\w*|"
          r"sorrow\w*|miserable|cr(?:y|ies|ied|ying)|tears?|smil\w*|laugh\w*)\b",
    "tr": r"\b(?:mutlu\w*|mutsuz\w*|üzgün\w*|üzül\w*|üzü\w*|üzer|sevin\w*|ağla\w*|neşe\w*|keder\w*|"
          r"hüzün\w*|hüzn\w*|gül\w*)\b",
}
HAPPY_WORDS = {"en": r"\b(?:happ(?:y|ier|iest|iness|ily)|glad\w*|joy\w*|cheerful\w*|smil\w*|laugh\w*)\b",
               "tr": r"\b(?:mutlu\w*|sevin\w*|neşe\w*|gül\w*)\b"}
SAD_WORDS = {"en": r"\b(?:unhapp\w*|sad\w*|upset\w*|sorrow\w*|miserable|cr(?:y|ies|ied|ying)|tears?)\b",
             "tr": r"\b(?:mutsuz\w*|üzgün\w*|üzül\w*|üzü\w*|üzer|ağla\w*|keder\w*|hüzün\w*|hüzn\w*)\b"}


def lower(text: str, lang: str) -> str:
    """Turkish has dotted/dotless i: 'I'->'ı' and 'İ'->'i' (Python's lower() gets this wrong)."""
    if not isinstance(text, str):
        return ""
    if lang == "tr":
        text = text.replace("I", "ı").replace("İ", "i")
    return text.lower()


def clean(text: str, lang: str) -> str:
    text = lower(text, lang)
    text = re.sub(r"[^\w\s]", " ", text)                  # punctuation -> space
    text = re.sub(r"\d+", " ", text)                       # digits
    return re.sub(r"\s+", " ", text).strip()


def mask_emotion_words(text: str, lang: str, token: str = "emoword") -> str:
    """Replace every emotion-naming word by a neutral token (applied after cleaning)."""
    return re.sub(EMOTION_WORDS[lang], token, text)


def make_tokenizer(lang: str, stem: bool = True, stop: bool = True):
    stemmer = _STEMMERS.get(lang) if stem else None
    stops = STOP_WORDS[lang] if stop else set()

    def tokenize(text: str):
        toks = [t for t in text.split() if len(t) > 1 and t not in stops]
        return stemmer.stemWords(toks) if stemmer else toks
    return tokenize


def has_stemmer() -> bool:
    return bool(_STEMMERS)


# --------------------------------------------------------------------------- #
# Themes of children's lives (notebook 08 and the app)
# --------------------------------------------------------------------------- #
# Applied to cleaned, lower-cased text. A reflection can have several themes.
# The English lists were checked on the KIDO translations; the Turkish lists are a
# first version for the app and have not been evaluated in the same way.
THEMES = {
    "en": {
        "family": r"\b(?:famil\w*|mother\w*|mom\w*|mum\w*|father\w*|dad\w*|parents?|brothers?|sisters?|siblings?|grand\w*|aunts?|uncles?|cousins?|bab(?:y|ies))\b",
        "friends": r"\b(?:friend\w*)\b",
        "school and lessons": r"\b(?:schools?|teachers?|lessons?|class(?:es|mates?|room)?|exams?|tests?|homework|report card)\b",
        "being alone or left out": r"\b(?:alone|lonel\w*|nobody|no one|left out|exclud\w*|ignor\w*)\b",
        "death and loss": r"\b(?:die|died|dies|dying|dead|death|funeral|graves?|passed away|lost|loss|lose|losing)\b",
        "illness and injury": r"\b(?:sick\w*|ill|illness\w*|hospital\w*|hurt\w*|injur\w*|pain\w*|doctors?|diseases?|fell|broke)\b",
        "conflict and anger": r"\b(?:fight\w*|fought|argu\w*|shout\w*|yell\w*|angry|anger|scold\w*|hit|hitting|beat\w*|bull(?:y|ied|ying)|insult\w*)\b",
        "animals": r"\b(?:animals?|cats?|dogs?|birds?|pets?|kittens?|pupp(?:y|ies)|fish\w*|horses?)\b",
        "nature and environment": r"\b(?:nature|trees?|forests?|flowers?|sea|river|garden|pollut\w*|environment\w*|trash|garbage)\b",
        "war and disaster": r"\b(?:wars?|fires?|burn\w*|earthquakes?|floods?|bombs?|soldiers?|disasters?)\b",
        "play and games": r"\b(?:play\w*|games?|toys?|ball|park|football|soccer|swing\w*|bikes?|bicycles?)\b",
        "celebrations and trips": r"\b(?:birthday\w*|holiday\w*|vacation\w*|part(?:y|ies)|gifts?|presents?|bayram|eid|new year|trips?|picnic\w*|travel\w*)\b",
        "separation, missing someone": r"\b(?:miss\w*|leav\w*|left|mov(?:e|ed|ing)|away|goodbye|far|separat\w*)\b",
    },
    "tr": {
        "family": r"\b(?:aile\w*|anne\w*|baba\w*|kardeş\w*|abla\w*|abi\w*|ağabey\w*|dede\w*|nine\w*|babaanne\w*|anneanne\w*|teyze\w*|hala\w*|amca\w*|dayı\w*|kuzen\w*|bebe\w*)\b",
        "friends": r"\b(?:arkadaş\w*)\b",
        "school and lessons": r"\b(?:okul\w*|öğretmen\w*|ders\w*|sınav\w*|ödev\w*|karne\w*|sınıf\w*)\b",
        "being alone or left out": r"\b(?:yalnız\w*|kimse\w*|dışla\w*)\b",
        "death and loss": r"\b(?:öl\w*|vefat\w*|kaybet\w*|kayıp\w*|mezar\w*|cenaze\w*)\b",
        "illness and injury": r"\b(?:hasta\w*|yaralan\w*|acı\w*|ağrı\w*|doktor\w*|kırıl\w*|düş\w*)\b",
        "conflict and anger": r"\b(?:kavga\w*|kız\w*|bağır\w*|vur\w*|döv\w*|küs\w*|azarla\w*|hakaret\w*)\b",
        "animals": r"\b(?:hayvan\w*|kedi\w*|köpe\w*|kuş\w*|balık\w*|at|atlar\w*)\b",
        "nature and environment": r"\b(?:doğa\w*|ağaç\w*|orman\w*|çiçe\w*|deniz\w*|nehir\w*|bahçe\w*|çevre\w*|çöp\w*|kirli\w*)\b",
        "war and disaster": r"\b(?:savaş\w*|yangın\w*|yan\w*|deprem\w*|sel|bomba\w*|asker\w*|afet\w*)\b",
        "play and games": r"\b(?:oyun\w*|oyna\w*|oyuncak\w*|top|park\w*|futbol\w*|salıncak\w*|bisiklet\w*)\b",
        "celebrations and trips": r"\b(?:doğum günü\w*|bayram\w*|tatil\w*|parti\w*|hediye\w*|gezi\w*|piknik\w*|yolculuk\w*)\b",
        "separation, missing someone": r"\b(?:özle\w*|ayrıl\w*|taşın\w*|uzak\w*|veda\w*)\b",
    },
}

# --------------------------------------------------------------------------- #
# Words that an adult should read (the app only)
# --------------------------------------------------------------------------- #
# These lists do not decide anything. A match means: a person should read what the
# child wrote. "today" = follow the school's child-protection procedure if the
# meaning is confirmed; "soon" = worth a conversation with the child.
_FAMILY_EN = r"(?:mother|mom|mum|father|dad|parents?|stepfather|stepmother|stepdad|stepmom|brother|sister|uncle|grand\w*)"
_FAMILY_TR = r"(?:anne\w*|baba\w*|üvey\w*|abi\w*|ağabey\w*|abla\w*|amca\w*|dayı\w*|dede\w*)"
CONCERNS = {
    "en": [
        ("today", "hurt by an adult or family member",
         rf"\b{_FAMILY_EN}\b[^.!?]{{0,40}}\b(?:hit|hits|hitting|beat|beats|beaten|beating|kick\w*|slap\w*|punch\w*"
         rf"|hurt(?:s|ing)? (?:me|my|her|him)\b|burn(?:ed|s|t)? me)(?!\s+by\s+(?:a\s+)?car)"),
        ("today", "thoughts of dying or self-harm",
         r"\b(?:kill myself|want to die|wanna die|wish i (?:was|were) dead|hurt myself|end my life|suicid\w*"
         r"|(?:don'?t|do not) want to live(?! in))"),
        ("today", "unwanted touching or abuse",
         r"\b(?:touch(?:ed|es|ing)? me|touch(?:ed|es)? my (?:body|private)|private parts|undress\w*|molest\w*"
         r"|abus\w* me|(?:i|i'm|i am) (?:was |being |got )?abused)\b"),
        ("today", "neglect or being left without care",
         r"\b(?:nobody|no one) (?:takes care|looks after|feeds|cares for)|lock(?:ed|s)? me\b|kicked me out"
         r"|nothing to eat|(?:we|i) (?:have|had|get) no food|(?:am|was|always) hungry"
         r"|(?:alone at home|home alone)[^.!?]{0,40}\bno food|\bno food[^.!?]{0,40}(?:alone at home|home alone)"),
        ("today", "afraid of a family member or of being at home",
         rf"\b(?:afraid|scared|fear)\s+(?:of\s+)?(?:my\s+)?{_FAMILY_EN}\b(?!\s+(?:will|would|might|could|may|dying|die))"
         rf"|\b(?:afraid|scared)\s+(?:at|to go|of going)\s+home\b"),
        ("soon", "parents fighting or arguing at home",
         rf"\b{_FAMILY_EN}\b[^.!?]{{0,40}}\b(?:fight\w*|fought|argu\w*|shout\w*|yell\w*|scream\w*|drunk|drinks)\b"),
        ("soon", "often alone at home",
         r"\b(?:alone at home|home alone)\b"),
        ("soon", "hurt or bullied by other children",
         r"\b(?:bull(?:y|ied|ies|ying)|beat me|(?<!car )(?<!ball )hits? me|(?<!car )kicked me|make fun of me|laugh at me"
         r"|excluded|nobody plays with me|no one plays with me)\b"),
    ],
    "tr": [
        ("today", "hurt by an adult or family member",
         rf"\b{_FAMILY_TR}\b[^.!?]{{0,40}}\b(?:döv\w*|vur\w*|tokat\w*|tekme\w*|canımı acıt\w*|canımı yak\w*)"),
        ("today", "thoughts of dying or self-harm",
         r"\b(?:ölmek istiyorum|ölsem|kendimi öldür\w*|intihar\w*|yaşamak istemiyorum|canıma kıy\w*|kendime zarar\w*)"),
        ("today", "unwanted touching or abuse",
         r"\b(?:bana dokun\w*|elledi\w*|beni taciz\w*|bana taciz\w*|istismar edil\w*)"),
        ("today", "neglect or being left without care",
         r"\b(?:kimse bakm\w*|kilitle\w*|evden kov\w*|aç kal\w*|yiyecek bir şey yok\w*)"),
        ("today", "afraid of a family member or of being at home",
         r"\b(?:baba|anne|abi|ağabey|abla|amca|dayı|üvey \w+)\w*(?:dan|den|tan|ten) kork\w*|\bevde kork\w*"),
        ("soon", "parents fighting or arguing at home",
         rf"\b{_FAMILY_TR}\b[^.!?]{{0,40}}\b(?:sarhoş\w*|içki\w*|bağır\w*|kavga\w*|tartış\w*)"),
        ("soon", "often alone at home",
         r"\bevde yalnız\w*"),
        ("soon", "hurt or bullied by other children",
         r"\b(?:zorbal\w*|alay ed\w*|dalga geç\w*|dışla\w*|beni döv\w*|bana vur\w*|kimse benimle oyna\w*)"),
    ],
}


def themes(text: str, lang: str) -> list[str]:
    t = clean(text, lang)
    return [name for name, pat in THEMES[lang].items() if re.search(pat, t)]


def concerns(text: str, lang: str) -> list[dict]:
    """Phrases an adult should read. Each hit: level, what it may be about, and the matched words."""
    t = lower(text, lang)
    hits = []
    for level, label, pat in CONCERNS[lang]:
        m = re.search(pat, t)
        if m:
            hits.append({"level": level, "about": label, "words": m.group(0)})
    if any(h["about"] == "hurt by an adult or family member" for h in hits):
        # the same words already point to an adult; do not also call it bullying or a fight between parents
        hits = [h for h in hits if h["about"] not in ("hurt or bullied by other children",
                                                      "parents fighting or arguing at home")]
    return hits


def names_emotion(text: str, lang: str) -> str | None:
    t = clean(text, lang)
    if re.search(SAD_WORDS[lang], t):
        return "Sadness"
    if re.search(HAPPY_WORDS[lang], t):
        return "Happiness"
    return None
