"""Rule-based Tamil-to-Roman converter (PRD 4.1, 3.3)."""
import unittest

from tanglish_asr.translit import VERSION, romanise


class RomaniseTest(unittest.TestCase):
    def test_vowels_and_vowel_signs(self):
        self.assertEqual(romanise('நான்'), 'naan')
        self.assertEqual(romanise('அம்மா'), 'ammaa')
        self.assertEqual(romanise('வீடு'), 'veedu')

    def test_stops_depend_on_position(self):
        self.assertEqual(romanise('படம்'), 'padam')        # initial p, single medial stop is voiced
        self.assertEqual(romanise('பக்கம்'), 'pakkam')     # doubled stays unvoiced
        self.assertEqual(romanise('அங்கே'), 'ange')        # after a nasal: ng
        self.assertEqual(romanise('வந்து'), 'vandhu')
        self.assertEqual(romanise('பஞ்சு'), 'panju')

    def test_colloquial_spellings(self):
        self.assertEqual(romanise('இருக்கு'), 'irukku')
        self.assertEqual(romanise('பண்றேன்'), 'panren')
        self.assertEqual(romanise('காற்று'), 'kaatru')
        self.assertEqual(romanise('சரி'), 'sari')
        self.assertEqual(romanise('வீட்ல'), 'veetla')  # a stop closing a syllable stays unvoiced

    def test_english_digits_punctuation_and_suffixes_survive(self):
        self.assertEqual(romanise('நான் office-க்கு 10 மணிக்கு வரேன், okay?'),
                         'naan office-kku 10 manikku varen, okay?')

    def test_already_roman_text_is_unchanged_and_version_is_pinned(self):
        self.assertEqual(romanise('Meeting  start aachu.'), 'Meeting  start aachu.')
        self.assertTrue(VERSION)

    def test_no_tamil_letters_remain(self):
        out = romanise('ஞாயிற்றுக்கிழமை ஸ்கூல் ஜாலி ஃபோன் ஔவை ௧')
        self.assertFalse([c for c in out if '\u0b80' <= c <= '\u0bff'], out)


if __name__ == '__main__':
    unittest.main()
