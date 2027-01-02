"""Phase 1 analysis of returned listener files. Every transcript and rating here is synthetic."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

from tanglish_asr import listener_audit as audit
from tanglish_asr.listening import build_comparison

ITEMS = ['item_1', 'item_2', 'item_3', 'item_4']
SPLIT = [{'clip_id': f'fake{i}', 'speaker_id': f'spk{i % 2}', 'duration_s': 5.0, 'text': 'alpha beta'}
         for i in range(1, 5)] + [{'clip_id': 'fake5', 'speaker_id': 'spk5', 'duration_s': 5.0, 'text': 'x'}]
KEY = [{'item': item, 'clip_id': f'fake{i}', 'inclusion_probability': '1' if i < 3 else '0.5'}
       for i, item in enumerate(ITEMS, 1)]


def page_rows(texts, unclear=()):
    return [{'item': item, 'audio': f'audio/{item}.wav', 'transcript': text,
             'unclear_or_cut': 'yes' if item in unclear else '', 'notes': '', 'seconds_spent': '30'}
            for item, text in zip(ITEMS, texts)]


def listeners():
    return audit.read_listeners(page_rows(['alpha beta', 'gamma delta', 'one two', '']),
                                page_rows(['Alpha, beta', 'gamma dilta', 'one two', 'three'], unclear={'item_3'}), ITEMS)


def filled(queue, **changes):
    rows = [{**row, 'adjudicated_transcript': 'gamma delta' if row['item'] == 'item_2' else 'one two',
             'adjudicator_id': 'synthetic-tester', 'adjudicated_at': '2000-01-01T00:00:00+00:00'} for row in queue]
    for row in rows:
        if row['item'] == 'item_4':
            row.update(adjudicated_transcript='', exclude='yes', reason='synthetic skip')
        row.update(changes.get(row['item'], {}))
    return rows


def result(texts):
    return {'predictions': [{'clip_id': f'fake{i}', 'prediction': text, 'capped': False}
                            for i, text in enumerate(texts, 1)]}


class FirstPassTest(unittest.TestCase):
    def test_report_and_adjudication_queue(self):
        a, b = listeners()
        report, queue = audit.agreement(a, b)
        self.assertEqual(report['blank'], {'A': ['item_4'], 'B': []})
        self.assertEqual(report['to_adjudicate'], ['item_2', 'item_3', 'item_4'])
        self.assertAlmostEqual(report['inter_listener']['a_as_reference']['wer'], 1 / 6)
        self.assertEqual(report['unclear_or_cut']['percent'], 0.75)
        self.assertEqual((queue[0]['transcript_A'], queue[0]['transcript_B']), ('gamma delta', 'gamma dilta'))

    def test_bad_files_are_refused(self):
        good = page_rows(['a', 'b', 'c', 'd'])
        other = page_rows(['a', 'b', 'c', 'e'])
        for bad in (good[:3], good + good[:1], [{**good[0], 'extra': ''}] + good[1:],
                    [{**good[0], 'audio': 'audio/x.wav'}] + good[1:]):
            with self.assertRaises(ValueError):
                audit.read_listeners(bad, other, ITEMS)
        with self.assertRaises(ValueError):
            audit.read_listeners(good, good)

    def test_typed_unclear_without_the_tick_is_adjudicated(self):
        rows = page_rows(['a [unclear]', 'b', 'c', 'd'])
        other = [{**row, 'seconds_spent': '31'} for row in rows]
        self.assertEqual([row['item'] for row in audit.agreement(*audit.read_listeners(rows, other, ITEMS))[1]],
                         ['item_1'])


class AdjudicationTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = listeners()
        self.queue = audit.agreement(self.a, self.b)[1]

    def test_final_references(self):
        references, excluded = audit.final_references(self.a, self.b, filled(self.queue))
        self.assertEqual(list(excluded), ['item_4'])
        self.assertEqual(references['item_1'], 'alpha beta')

    def test_unsafe_adjudications_are_refused(self):
        for changes in ({'item_2': {'transcript_A': 'edited'}}, {'item_2': {'adjudicator_id': ''}},
                        {'item_2': {'adjudicated_at': '2000-01-01T00:00:00'}},
                        {'item_2': {'adjudicated_transcript': 'gamma [unclear]'}},
                        {'item_4': {'exclude': '', 'adjudicated_transcript': 'three'}},
                        {'item_4': {'reason': ''}}):
            with self.assertRaises(ValueError, msg=str(changes)):
                audit.final_references(self.a, self.b, filled(self.queue, **changes))
        with self.assertRaises(ValueError):
            audit.final_references(self.a, self.b, filled(self.queue)[:-1])


class ScoreTest(unittest.TestCase):
    def run_score(self, systems, key=KEY):
        a, b = listeners()
        return audit.score(a, b, filled(audit.agreement(a, b)[1]), key, SPLIT, systems, draws=200)

    def test_weights_apply_and_identical_systems_differ_by_zero(self):
        texts = ['alpha beta', 'gamma delta', 'one nine', 'z', 'z']
        report = self.run_score({'one': result(texts), 'two': result(texts)})
        # Only item_3 has an error. Its weight is 2: 2 errors over 2 + 2 + 2 * 2 words.
        self.assertAlmostEqual(report['systems']['one']['wer']['estimate'], 0.25)
        self.assertAlmostEqual(report['systems']['one']['unweighted_sample']['wer'], 1 / 6)
        self.assertEqual(report['differences']['one minus two']['wer'], {'estimate': 0, 'low': 0, 'high': 0})
        self.assertEqual(report['sum_of_weights_before_exclusions'], 6)
        self.assertEqual(report['clips'], 3)

    def test_unconverted_missing_or_unweighted_inputs_are_refused(self):
        ok = result(['a'] * 5)
        for system in ({**ok, 'output_script': 'mixed'}, result(['a'] * 2)):
            with self.assertRaises(ValueError):
                self.run_score({'s': system})
        with self.assertRaises(ValueError):
            self.run_score({'s': ok}, key=[{**row, 'inclusion_probability': ''} for row in KEY])


class CategoryTest(unittest.TestCase):
    def test_marked_words_are_scored_per_category(self):
        a, b = listeners()
        done = filled(audit.agreement(a, b)[1])
        sheet = [{**row, 'labeller_id': 'synthetic-tester'} for row in audit.label_sheet(a, b, done)]
        self.assertEqual([row['item'] for row in sheet], ['item_1', 'item_2', 'item_3'])
        sheet[0]['english'], sheet[2]['number'] = 'alpha; beta', 'one; two | 2'
        system = {'s': result(['alpha x', 'gamma delta', 'one 2', 'z', 'z'])}
        report = audit.category_report(a, b, done, sheet, KEY, SPLIT, system)['systems']['s']
        self.assertEqual((report['english']['eligible'], report['english']['preserved']), (2, 1))
        self.assertEqual(report['number']['preserved'], 2)
        for change in ({'transcript': 'edited'}, {'labeller_id': ''}, {'english': 'absent'}, {'english': 'alpha; alpha'}):
            with self.assertRaises(ValueError, msg=str(change)):
                audit.category_report(a, b, done, [{**sheet[0], **change}] + sheet[1:], KEY, SPLIT, system)


class ComparisonTest(unittest.TestCase):
    def test_ties_and_unjudgeable_are_separate(self):
        clips = [{'clip_id': f'fake{i}', 'audio_path': 'x'} for i in range(1, 5)]
        texts = {clip['clip_id']: 't' for clip in clips}
        tasks, key = build_comparison(clips, texts, texts, seed=1)
        choices = {'fake1': None, 'fake2': 'equal', 'fake3': 'both_wrong', 'fake4': 'unjudgeable'}
        rows = []
        for task, entry in zip(tasks, key):
            choice = choices[entry['clip_id']] or ('A' if entry['a_is'] == 'first' else 'B')
            rows.append({**task, 'choice': choice})
        report = audit.comparison_summary({'j1': rows, 'j2': rows}, key, KEY, SPLIT, 'one', 'two', draws=200)
        self.assertEqual(report['counts'], {'one': 2, 'two': 0, 'equal': 2, 'both_wrong': 2, 'unjudgeable': 2})
        self.assertEqual(report['unjudgeable_rate'], 0.25)
        # weights 1, 1, 2 on scores 1, 0.5, 0.5
        self.assertAlmostEqual(report['weighted_clip_preference']['estimate'], 0.625)
        self.assertEqual(report['judge_agreement']['percent'], 1)
        with self.assertRaises(ValueError):
            audit.comparison_summary({'j1': [{**rows[0], 'choice': ''}] + rows[1:]}, key, KEY, SPLIT, 'one', 'two')


class SuffixTest(unittest.TestCase):
    def test_heard_is_decoded_and_kept_by_kind(self):
        key = [{'item': 'w1', 'draft_is': 'form_2', 'system': 's', 'kind': 'flagged'},
               {'item': 'w2', 'draft_is': 'form_1', 'system': 's', 'kind': 'control'}]
        sheet = [{**dict.fromkeys(audit.WORD_COLUMNS, ''), 'item': item, 'heard': '2', 'same_meaning': 'yes'}
                 for item in ('w1', 'w2')]
        other = [sheet[0], {**sheet[1], 'heard': 'both'}]
        report = audit.suffix_summary(sheet, other, key)
        self.assertEqual(report['groups']['s flagged']['listeners_agree'], {'draft': 1})
        self.assertEqual(report['groups']['s control']['listeners_disagree'], 1)
        self.assertEqual([d['item'] for d in report['disagreements']], ['w2'])
        with self.assertRaises(ValueError):
            audit.suffix_summary([{**sheet[0], 'heard': ''}, sheet[1]], other, key)


class OutputTest(unittest.TestCase):
    def test_command_writes_only_new_private_files(self):
        path = Path(__file__).resolve().parents[1] / 'experiments' / 'phase1_audit.py'
        spec = importlib.util.spec_from_file_location('phase1_audit', path)
        command = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(command)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                command.new_output(Path(folder) / 'r.json')
            command.PRIVATE = Path(folder)
            existing = Path(folder) / 'r.json'
            existing.write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                command.new_output(existing)


if __name__ == '__main__':
    unittest.main()
