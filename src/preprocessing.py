"""Text cleaning for Romanized Bangla comments.

Golden rule of this project: cleaning must NOT change how words are spelled.
Spelling variation (bhalo / valo / vlo, valooo, bol6i, b*l) is exactly what we
study, so we only remove things that are not words at all.

clean_text() does exactly four things:
    1. lowercase                    "Valo VIDEO"          -> "valo video"
    2. remove URLs                  "dekho https://x.y"   -> "dekho"
    3. remove @mentions             "@Golam vai kemon"    -> "vai kemon"
    4. collapse extra whitespace    "valo   \n\n video"   -> "valo video"

It does NOT:
    - change spelling, transliterate or spell-correct
    - shorten repeated letters      "valooo" stays "valooo"
    - remove emojis, punctuation, numbers or Bangla-script characters
"""

import re

# A URL starts with http:// or https://, or with "www." at the start of a word.
# The \b (word boundary) stops "howwww....." from being mistaken for a URL.
URL_PATTERN = re.compile(r"https?://\S+|\bwww\.\S+")

# An @mention is "@" + a username, where the "@" is at the START of a word.
#   (?<![\w@])  "not preceded by a letter, digit or @". This matters: people also
#               use "@" to replace a letter when censoring a word ("m@ggi",
#               "n@ki"). Those are spelling variants and must be kept.
#   [^\W\d]     the username must start with a letter (or _), so video
#               timestamps like "@0:25" are not removed.
#   \w*         the rest of the username.
MENTION_PATTERN = re.compile(r"(?<![\w@])@[^\W\d]\w*")

# Any run of whitespace: spaces, tabs, newlines, non-breaking spaces.
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text):
    """Return a cleaned copy of one comment (see the module docstring).

    >>> clean_text("Valooo  VIDEO\\n@Golam vai, m@ggi!!  https://youtu.be/x 😂")
    'valooo video vai, m@ggi!! 😂'
    """
    # Missing values (None or NaN) become an empty string.
    # (NaN is the only value that is not equal to itself.)
    if text is None or text != text:
        return ""
    text = str(text)

    text = text.lower()
    text = URL_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


# A token is one of:
#   - a word: letters/digits, optionally joined by a censoring symbol inside it
#     ("valo", "bol6i", "b*l", "m@ggi", "don't")
#   - a single "!" or "?" (tone)
#   - a single emoji
# Everything else (".", ",", "-", ...) is dropped. This also splits emojis and
# punctuation that are glued to a word: "hok🤬🤬" -> ["hok", "🤬", "🤬"].
TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:[*@$#%'][a-z0-9]+)*"
    r"|[!?]"
    r"|[\U0001F000-\U0001FAFF☀-➿⬀-⯿]"
)


def tokenize(text):
    """Split a cleaned comment into tokens. Spelling inside a word is never changed.

    >>> tokenize("valo na? hok🤬🤬 b*l falaiso... bol6i")
    ['valo', 'na', '?', 'hok', '🤬', '🤬', 'b*l', 'falaiso', 'bol6i']
    """
    return TOKEN_PATTERN.findall(text)
