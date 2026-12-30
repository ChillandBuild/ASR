"""Rule-based Tamil-to-Roman converter `C` (PRD 4.1). Only Tamil-script runs are touched.

Spelling follows common colloquial Tanglish (voiced single stops between vowels, 'dh' for medial
த, 'zh' for ழ). It has not been checked by a linguist, and it does not restore English words that
an ASR model wrote in Tamil letters. Change VERSION whenever any rule changes.
"""
from __future__ import annotations

import re
import unicodedata

VERSION = 'rules-v1'
_TAMIL_RUN = re.compile('[\u0b80-\u0bff\u200c\u200d]+')
_VIRAMA = '\u0bcd'
_INDEPENDENT = {'அ': 'a', 'ஆ': 'aa', 'இ': 'i', 'ஈ': 'ee', 'உ': 'u', 'ஊ': 'oo', 'எ': 'e', 'ஏ': 'e',
                'ஐ': 'ai', 'ஒ': 'o', 'ஓ': 'o', 'ஔ': 'au'}
_SIGNS = {'ா': 'aa', 'ி': 'i', 'ீ': 'ee', 'ு': 'u', 'ூ': 'oo', 'ெ': 'e', 'ே': 'e', 'ை': 'ai',
          'ொ': 'o', 'ோ': 'o', 'ௌ': 'au'}
_PLAIN = {'ங': 'ng', 'ஞ': 'nj', 'ண': 'n', 'ந': 'n', 'ம': 'm', 'ய': 'y', 'ர': 'r', 'ல': 'l', 'வ': 'v',
          'ழ': 'zh', 'ள': 'l', 'ற': 'r', 'ன': 'n', 'ஜ': 'j', 'ஶ': 'sh', 'ஷ': 'sh', 'ஸ': 's', 'ஹ': 'h'}
# stop: (at the start of a word, single after a vowel or glide, after its own nasal, doubled)
_STOPS = {'க': ('k', 'g', 'g', 'kk'), 'ச': ('s', 's', 'j', 'ch'), 'ட': ('t', 'd', 'd', 'tt'),
          'த': ('th', 'dh', 'dh', 'tth'), 'ப': ('p', 'b', 'b', 'pp')}
_NASALS = {'ங', 'ஞ', 'ண', 'ந', 'ம', 'ன'}


def _run(word: str) -> str:
    word = word.replace('\u200c', '').replace('\u200d', '')
    out: list[str] = []
    previous = None  # the consonant carrying a virama immediately before this letter
    started = False
    i = 0
    while i < len(word):
        char = word[i]
        following = word[i + 1] if i + 1 < len(word) else ''
        if char == 'ஃ':
            if following == 'ப':  # ஃப is the usual way to write f
                out.append('f')
                i += 2
                if i < len(word) and word[i] == _VIRAMA:
                    previous, i = 'ப', i + 1
                else:
                    sign = word[i] if i < len(word) else ''
                    out.append(_SIGNS.get(sign, 'a'))
                    i += sign in _SIGNS
                    previous = None
                started = True
                continue
            i += 1
            continue
        if char in _STOPS or char in _PLAIN:
            doubled_next = following == _VIRAMA and i + 2 < len(word) and word[i + 2] == char
            if char == 'ற' and doubled_next:  # ற்ற sounds like 'tr'
                out.append('t')
                previous, started = None, True
                i += 2
                continue
            if char in _STOPS:
                initial, medial, after_nasal, doubled = _STOPS[char]
                if doubled_next:  # write the pair once, from the second letter
                    previous, i = char, i + 2
                    continue
                if previous == char:
                    text = doubled
                elif not started:
                    text = initial
                elif previous in _NASALS:
                    # ங்க is written 'ng', which the nasal has already produced
                    text = '' if previous == 'ங' else after_nasal
                elif previous in _STOPS or following == _VIRAMA:
                    text = initial  # after another stop, or closing a syllable: unvoiced
                else:
                    text = medial
            else:
                text = _PLAIN[char]
                if char == 'ஞ' and following == _VIRAMA:
                    text = 'n'
            out.append(text)
            started = True
            if following == _VIRAMA:
                previous, i = char, i + 2
            elif following in _SIGNS:
                out.append(_SIGNS[following])
                previous, i = None, i + 2
            else:
                out.append('a')
                previous, i = None, i + 1
            continue
        if char in _INDEPENDENT:
            out.append(_INDEPENDENT[char])
            previous, started = None, True
        elif unicodedata.category(char) == 'Nd':
            out.append(str(unicodedata.digit(char)))
        i += 1
    return ''.join(out)


def romanise(text: str) -> str:
    return _TAMIL_RUN.sub(lambda match: _run(unicodedata.normalize('NFC', match.group())), text)
