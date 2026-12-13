import re

from src.utils.url_utils import extract_path

LANG_CODE_RE = re.compile(r"^([a-z]{2})(?:-[a-z]{2,3})?$")
ISO_639_1_CODES = frozenset(
    """
    aa ab ae af ak am an ar as av ay az ba be bg bi bm bn bo br bs ca ce ch co cr cs
    cu cv cy da de dv dz ee el en eo es et eu fa ff fi fj fo fr fy ga gd gl gn gu gv
    ha he hi ho hr ht hu hy hz ia id ie ig ii ik io is it iu ja jv ka kg ki kj kk kl
    km kn ko kr ks ku kv kw ky la lb lg li ln lo lt lu lv mg mh mi mk ml mn mr ms mt
    my na nb nd ne ng nl nn no nr nv ny oc oj om or os pa pi pl ps pt qu rm rn ro ru
    rw sa sc sd se sg si sk sl sm sn so sq sr ss st su sv sw ta te tg th ti tk tl tn
    to tr ts tt tw ty ug uk ur uz ve vi vo wa wo xh yi yo za zh zu
    """.split()
)
COUNTRY_CODES_USED_AS_LANGUAGES = frozenset({"cn", "cz", "jp", "ua"})
KNOWN_LANG_CODES = ISO_639_1_CODES | COUNTRY_CODES_USED_AS_LANGUAGES
ENGLISH_FOLDERS = ("en", "en-us", "en-gb")


def is_lang_code(segment: str) -> bool:
    match = LANG_CODE_RE.match(segment)
    return match is not None and match.group(1) in KNOWN_LANG_CODES


def _has_lang_segment(parts: list[str]) -> str | None:
    for p in parts:
        if is_lang_code(p):
            return p
    return None


def _relative_parts(url: str, base_path: str) -> list[str]:
    path = extract_path(url)
    if path.startswith(base_path):
        path = path[len(base_path) :]
    return [p for p in path.strip("/").split("/") if p]


def _url_language(url: str, base_path: str, base_url_lang: str | None) -> str | None:
    if base_url_lang and extract_path(url).startswith(base_path):
        return base_url_lang
    return _has_lang_segment(_relative_parts(url, base_path))


def filter_language_urls(urls: list[str], base_url: str) -> list[str]:
    if not urls:
        return urls

    base_path = extract_path(base_url).rstrip("/") + "/"
    base_url_parts = [p for p in extract_path(base_url).strip("/").split("/") if p]
    base_url_lang = _has_lang_segment(base_url_parts)

    all_lang_codes: set[str] = set()
    for url in urls:
        lang = _url_language(url, base_path, base_url_lang)
        if lang:
            all_lang_codes.add(lang)

    if len(all_lang_codes) < 2:
        return urls

    for enf in ENGLISH_FOLDERS:
        if enf in all_lang_codes:
            return [
                u for u in urls if _url_language(u, base_path, base_url_lang) == enf
            ]

    return [u for u in urls if _url_language(u, base_path, base_url_lang) is None]
