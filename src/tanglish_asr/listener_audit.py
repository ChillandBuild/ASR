"""Turn returned Phase 1 listener files into checked results (docs/phase1_pilot_protocol.md).

Inputs are the CSV that experiments/listener_page.html downloads, the comparison sheets of
`study tasks` and the word sheets of experiments/make_suffix_audit.py. Reports hold transcript text,
so they belong in private_outputs/.

Population figures weight each clip by 1 / inclusion_probability and resample speakers. The interval
ignores the design's strata and finite population.
"""
from __future__ import annotations

import collections
import itertools

from .evaluate import check_review, edit_counts, score_pairs
from .faithful_metrics import clip_outcomes, summarise
from .listening import decode_ratings
from .normalize import cleanup
from .stats import (CHOICE_SCORES, DRAWS, krippendorff_alpha, paired_bootstrap, percent_agreement,
                    preference)
from .study import prediction_rows

PAGE_COLUMNS = ('item', 'audio', 'transcript', 'unclear_or_cut', 'notes', 'seconds_spent')
ADJUDICATOR_COLUMNS = ('adjudicated_transcript', 'reason', 'exclude', 'adjudicator_id', 'adjudicated_at')
WORD_COLUMNS = ('item', 'audio', 'words_before', 'form_1', 'form_2', 'words_after', 'heard', 'same_meaning',
                'actual_word', 'notes')

CATEGORIES = ('english', 'suffix', 'negation', 'person', 'name', 'number', 'particle')


def _by_item(rows: list[dict], name: str) -> dict:
    indexed = {row['item']: row for row in rows}
    if not rows or len(indexed) != len(rows):
        raise ValueError(f'{name}: empty file or duplicate item ids')
    return indexed


def _same_items(found: dict, expected, name: str) -> None:
    missing, unknown = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
    if missing or unknown:
        raise ValueError(f'{name}: {len(missing)} items missing {missing[:3]}, '
                         f'{len(unknown)} unknown {unknown[:3]}')


def _check_columns(rows: list[dict], columns: tuple, name: str) -> None:
    for row in rows:
        if set(row) != set(columns) or any(value is None for value in row.values()):
            raise ValueError(f'{name}: columns must be exactly {list(columns)}')


def read_listeners(a: list[dict], b: list[dict], items=None) -> tuple[dict, dict]:
    """Two downloaded files, checked and indexed by item. `items` is the expected id list."""
    sheets = []
    for name, rows in (('listener A', a), ('listener B', b)):
        _check_columns(rows, PAGE_COLUMNS, name)
        indexed = _by_item(rows, name)
        for item, row in indexed.items():
            if row['audio'] != f'audio/{item}.wav' or row['unclear_or_cut'] not in ('', 'yes'):
                raise ValueError(f"{name}: {item} has an edited audio or unclear_or_cut field")
        if items is not None:
            _same_items(indexed, items, name)
        sheets.append(indexed)
    first, second = sheets
    _same_items(second, first, 'listener B against listener A')
    if first == second:
        raise ValueError('the two files are identical, so they are not independent transcripts')
    return first, second


def categorical(units: list[list[str]]) -> dict:
    """Percent agreement, nominal alpha (None if only one label was used) and label counts."""
    return {'units': len(units), 'percent': percent_agreement(units), 'alpha': krippendorff_alpha(units),
            'counts': dict(collections.Counter(label for unit in units for label in unit))}


def _needs_adjudication(a: dict, b: dict) -> bool:
    first, second = cleanup(a['transcript']), cleanup(b['transcript'])
    marked = '[unclear]' in (a['transcript'] + b['transcript']).lower()  # typed, but the box was not ticked
    return first != second or not first or marked or 'yes' in (a['unclear_or_cut'], b['unclear_or_cut'])


def agreement(a: dict, b: dict) -> tuple[dict, list[dict]]:
    """Report and the adjudicator's sheet, from `read_listeners`. Both originals are copied unchanged."""
    blank = {name: [item for item, row in sheet.items() if not cleanup(row['transcript'])]
             for name, sheet in (('A', a), ('B', b))}
    pairs = [(cleanup(a[item]['transcript']), cleanup(b[item]['transcript'])) for item in a
             if item not in blank['A'] and item not in blank['B']]
    if not pairs:
        raise ValueError('no item was transcribed by both listeners')
    # WER depends on which transcript is the denominator, so both directions are reported.
    both = {'a_as_reference': score_pairs(pairs), 'b_as_reference': score_pairs([(y, x) for x, y in pairs])}
    queue = []
    for item in a:
        if _needs_adjudication(a[item], b[item]):
            queue.append({'item': item, 'audio': a[item]['audio'],
                          **{f'{field}_{name}': sheet[item][field]
                             for name, sheet in (('A', a), ('B', b))
                             for field in ('transcript', 'unclear_or_cut', 'notes')},
                          **dict.fromkeys(ADJUDICATOR_COLUMNS, '')})
    report = {
        'items': len(a), 'blank': blank, 'compared': len(pairs),
        'identical_after_cleanup': sum(x == y for x, y in pairs),
        'inter_listener': {name: {k: score[k] for k in ('wer', 'cer')} for name, score in both.items()},
        'unclear_or_cut': categorical([[sheet[item]['unclear_or_cut'] or 'no' for sheet in (a, b)] for item in a]),
        'minutes_spent': {name: round(sum(float(row['seconds_spent']) for row in sheet.values()) / 60, 1)
                          for name, sheet in (('A', a), ('B', b))},
        'to_adjudicate': [row['item'] for row in queue],
    }
    return report, queue


def final_references(a: dict, b: dict, adjudication: list[dict]) -> tuple[dict, dict]:
    """(item to reference, excluded item to reason). Agreed items keep listener A's text."""
    needed = [item for item in a if _needs_adjudication(a[item], b[item])]
    if not needed and not adjudication:
        return {item: a[item]['transcript'] for item in a}, {}
    rows = _by_item(adjudication, 'adjudication')
    _same_items(rows, needed, 'adjudication')
    references, excluded = {item: a[item]['transcript'] for item in a if item not in rows}, {}
    for item, row in rows.items():
        for name, sheet in (('A', a), ('B', b)):
            for field in ('transcript', 'unclear_or_cut', 'notes'):
                # Excel rewrites line endings; that is not an edit.
                if row.get(f'{field}_{name}', '').split() != sheet[item][field].split():
                    raise ValueError(f'adjudication: {item} changes the original {field}_{name}')
        check_review([{'clip_id': item, 'review_status': 'approved', 'reviewer': row.get('adjudicator_id', ''),
                       'reviewed_at': row.get('adjudicated_at', '')}])
        exclude, text = row['exclude'].strip().lower(), row['adjudicated_transcript'].strip()
        if exclude not in ('', 'yes'):
            raise ValueError(f"adjudication: {item} exclude must be 'yes' or empty")
        if exclude:
            if not row['reason'].strip():
                raise ValueError(f'adjudication: {item} is excluded without a reason')
            excluded[item] = row['reason'].strip()
            continue
        if not cleanup(a[item]['transcript']) or not cleanup(b[item]['transcript']):
            raise ValueError(f'adjudication: {item} lacks two first passes, so it must be excluded')
        if not cleanup(text) or '[unclear]' in text.lower():
            raise ValueError(f'adjudication: {item} needs a complete transcript, or exclude it with a reason')
        references[item] = text
    return references, excluded


def label_sheet(a: dict, b: dict, adjudication: list[dict]) -> list[dict]:
    """One row per kept clip, for marking the words of each category in the locked reference."""
    references, _ = final_references(a, b, adjudication)
    return [{'item': item, 'audio': a[item]['audio'], 'transcript': references[item],
             **dict.fromkeys(CATEGORIES, ''), 'labeller_id': ''} for item in a if item in references]


def label_spans(row: dict) -> list[dict]:
    """Cells read 'word; word'. 'two | 2' also accepts 2. A word listed twice means its next occurrence."""
    spans = []
    for category in CATEGORIES:
        seen: collections.Counter = collections.Counter()
        for entry in row[category].split(';'):
            text, *accept = [part.strip() for part in entry.split('|')]
            if not text:
                if accept:
                    raise ValueError(f"labels: {row['item']} {category} has an alternative without a word")
                continue
            spans.append({'category': category, 'text': text, 'accept': [form for form in accept if form],
                          'occurrence': seen[cleanup(text)]})
            seen[cleanup(text)] += 1
    return spans


def category_report(a: dict, b: dict, adjudication: list[dict], labels: list[dict], key: list[dict],
                    split: list[dict], systems: dict[str, dict]) -> dict:
    """Share of marked words each system kept, per category. Describes the sample; not weighted."""
    chosen = selection(key, split)
    _same_items(a, chosen, 'listener files against the selection key')
    expected = _by_item(label_sheet(a, b, adjudication), 'references')
    rows = _by_item(labels, 'labels')
    _same_items(rows, expected, 'labels')
    spans = {}
    for item, row in rows.items():
        if row['transcript'].split() != expected[item]['transcript'].split():
            raise ValueError(f'labels: {item} changes the locked transcript')
        if not row['labeller_id'].strip():
            raise ValueError(f'labels: {item} has no labeller_id, so it may not have been checked')
        spans[item] = label_spans(row)
    records = [{**chosen[item]['record'], 'text': row['transcript']} for item, row in expected.items()]
    report = {}
    for name, result in systems.items():
        outputs = {row['clip_id']: row['cleaned_text'] for row in _system_rows(name, result, records)}
        report[name] = summarise([outcome for item, row in expected.items() for outcome in clip_outcomes(
            row['transcript'], outputs[chosen[item]['record']['clip_id']], spans[item])])
    return {'sample': 'audited clips, unweighted', 'clips': len(expected), 'systems': report}


def _system_rows(name: str, result: dict, records: list[dict]) -> list[dict]:
    if result.get('output_script') == 'mixed':
        raise ValueError(f'{name}: convert mixed script first (python -m tanglish_asr.study convert)')
    ids = [record['clip_id'] for record in records]
    found = {row['clip_id']: row for row in result['predictions']}
    if len(found) != len(result['predictions']) or not set(ids) <= set(found):
        raise ValueError(f'{name}: predictions are duplicated or do not cover every audited clip')
    return prediction_rows({**result, 'predictions': [found[i] for i in ids]}, records, name, 'adjudicated')


def selection(key: list[dict], split: list[dict]) -> dict:
    """Item to split record, sampling weight and speaker group, from the frozen selection file."""
    records = {record['clip_id']: record for record in split}
    chosen = {}
    for item, row in _by_item(key, 'selection key').items():
        probability = float(row.get('inclusion_probability') or 0)
        if not 0 < probability <= 1:
            raise ValueError(f'selection key: {item} needs an inclusion_probability in (0, 1]')
        if row['clip_id'] not in records:
            raise ValueError(f'selection key: {item} is not a clip of this split')
        record = records[row['clip_id']]
        chosen[item] = {'record': record, 'weight': 1 / probability,
                        'group': record.get('speaker_id') or record['clip_id']}
    if len({entry['record']['clip_id'] for entry in chosen.values()}) != len(chosen):
        raise ValueError('selection key: a clip is listed twice')
    return chosen


def weighted_rate(values: dict, weights: dict, groups: dict, draws: int = DRAWS, other: dict | None = None) -> dict:
    """Sum(weight * numerator) / sum(weight * denominator) with a speaker interval.

    `values` maps id to (numerator, denominator). With `other`, the difference values minus other.
    """
    def scaled(table):
        return {key: (weights[key] * n, weights[key] * d) for key, (n, d) in table.items()}

    zero = {key: (0, d) for key, (_, d) in values.items()}
    result = paired_bootstrap(scaled(values), scaled(other or zero), groups, draws=draws)
    return {'estimate': result['difference'], 'low': result['low'], 'high': result['high']}


def score(a: dict, b: dict, adjudication: list[dict], key: list[dict], split: list[dict],
          systems: dict[str, dict], draws: int = DRAWS) -> dict:
    """Systems rescored against the adjudicated references, on the audited clips only."""
    chosen = selection(key, split)
    _same_items(a, chosen, 'listener files against the selection key')
    references, excluded = final_references(a, b, adjudication)
    kept = [item for item in chosen if item in references]
    if not kept:
        raise ValueError('every clip is excluded')
    records = [{**chosen[item]['record'], 'text': references[item]} for item in kept]
    weights = {chosen[item]['record']['clip_id']: chosen[item]['weight'] for item in kept}
    groups = {chosen[item]['record']['clip_id']: chosen[item]['group'] for item in kept}

    report, counts = {'systems': {}, 'differences': {}}, {}
    for name, result in systems.items():
        rows = _system_rows(name, result, records)
        words = {row['clip_id']: (sum(row['error_counts'][k] for k in ('substitutions', 'deletions', 'insertions')),
                                  row['error_counts']['reference_units']) for row in rows}
        characters = {}
        for record, row in zip(records, rows):
            edits = edit_counts(list(cleanup(record['text'])), list(row['cleaned_text']))
            characters[record['clip_id']] = (edits['substitutions'] + edits['deletions'] + edits['insertions'],
                                             edits['reference_units'])
        counts[name] = (words, characters)
        pairs = [(cleanup(record['text']), row['cleaned_text']) for record, row in zip(records, rows)]
        report['systems'][name] = {
            'wer': weighted_rate(words, weights, groups, draws),
            'cer': weighted_rate(characters, weights, groups, draws),
            'unweighted_sample': score_pairs(pairs),
            'word_capped': sum(row['caps']['word'] for row in rows),
            'failed_clips': sum(row['failure'] is not None for row in rows)}
    for first, second in itertools.combinations(systems, 2):
        report['differences'][f'{first} minus {second}'] = {
            measure: weighted_rate(counts[first][i], weights, groups, draws, other=counts[second][i])
            for i, measure in enumerate(('wer', 'cer'))}

    listeners = {}
    both = [item for item in kept if cleanup(a[item]['transcript']) and cleanup(b[item]['transcript'])]
    for i, measure in enumerate(('wer', 'cer')):
        values = {}
        for item in both:
            reference, other = cleanup(a[item]['transcript']), cleanup(b[item]['transcript'])
            units = (lambda text: text.split()) if measure == 'wer' else list
            edits = edit_counts(units(reference), units(other))
            values[chosen[item]['record']['clip_id']] = (
                edits['substitutions'] + edits['deletions'] + edits['insertions'], edits['reference_units'])
        listeners[measure] = weighted_rate(values, weights, groups, draws)

    # How far the machine draft is from what the listeners settled on.
    drafts = [(cleanup(references[item]), cleanup(chosen[item]['record']['text'])) for item in kept]
    return {'references': 'adjudicated listener transcripts', 'clips': len(kept), 'excluded': excluded,
            'speakers': len(set(groups.values())), 'split_clips': len(split),
            # Should be near split_clips. A large gap means the probabilities are wrong.
            'sum_of_weights_before_exclusions': sum(entry['weight'] for entry in chosen.values()),
            'inter_listener_a_as_reference': listeners,
            'draft_against_adjudicated': {'clips_changed': sum(x != y for x, y in drafts),
                                          **{k: v for k, v in score_pairs(drafts).items() if k in ('wer', 'cer')}},
            **report}


def comparison_summary(sheets: dict[str, list[dict]], comparison_key: list[dict], key: list[dict],
                       split: list[dict], first: str, second: str, draws: int = DRAWS) -> dict:
    """One system pair. `sheets` maps judge id to that judge's filled comparison sheet.

    `first` and `second` name the systems given to `study tasks` as --a and --b.
    """
    items = _by_item(comparison_key, 'comparison key')
    chosen = {entry['record']['clip_id']: entry for entry in selection(key, split).values()}
    unaudited = [row['clip_id'] for row in comparison_key if row['clip_id'] not in chosen]
    if unaudited:
        raise ValueError(f'{len(unaudited)} compared clips are not in the selection key')
    ratings = []
    for judge, rows in sheets.items():
        _same_items(_by_item(rows, judge), items, judge)
        blank = [row['item'] for row in rows if not row['choice'].strip()]
        if blank:
            raise ValueError(f'{judge}: {len(blank)} items have no choice, e.g. {blank[:3]}')
        ratings += decode_ratings(rows, comparison_key, judge)
    groups = {clip: entry['group'] for clip, entry in chosen.items()}
    speaker_equal = preference(ratings, groups, draws=draws)
    by_clip = collections.defaultdict(list)
    for row in ratings:
        by_clip[row['clip_id']].append(row['choice'])
    values = {}
    for clip, choices in by_clip.items():
        scores = [CHOICE_SCORES[c] for c in choices if CHOICE_SCORES[c] is not None]
        if scores:
            values[clip] = (sum(scores) / len(scores), 1)
    counts = speaker_equal.pop('counts')
    names = {'first': first, 'second': second}
    report = {
        'score_is_preference_for': first, 'against': second, 'judges': list(sheets),
        'ratings': len(ratings), 'clips_compared': len(by_clip), 'clips_judgeable': len(values),
        'counts': {names.get(choice, choice): count for choice, count in counts.items()},
        'equal_rate': counts['equal'] / len(ratings), 'both_wrong_rate': counts['both_wrong'] / len(ratings),
        'unjudgeable_rate': counts['unjudgeable'] / len(ratings),
        'weighted_clip_preference': weighted_rate(
            values, {clip: chosen[clip]['weight'] for clip in values}, groups, draws),
        'speaker_equal_preference_unweighted': speaker_equal,
    }
    if len(sheets) > 1:
        report['judge_agreement'] = categorical(list(by_clip.values()))
    return report


def suffix_summary(a: list[dict], b: list[dict], key: list[dict]) -> dict:
    """The targeted word check. Enriched sample: counts only, never a rate for the 833 clips."""
    entries = _by_item(key, 'suffix key')
    answers = []
    for name, rows in (('listener A', a), ('listener B', b)):
        _check_columns(rows, WORD_COLUMNS, name)
        indexed = _by_item(rows, name)
        _same_items(indexed, entries, name)
        decoded = {}
        for item, row in indexed.items():
            heard, meaning = row['heard'].strip().lower(), row['same_meaning'].strip().lower()
            if heard not in ('1', '2', 'both', 'neither', 'unclear') or meaning not in ('yes', 'no', 'unsure'):
                raise ValueError(f'{name}: {item} has a blank or unknown heard or same_meaning value')
            if heard == 'neither' and not row['actual_word'].strip():
                raise ValueError(f"{name}: {item} is 'neither' without actual_word")
            if heard in ('1', '2'):
                heard = 'draft' if entries[item]['draft_is'] == f'form_{heard}' else 'system'
            decoded[item] = {'heard': heard, 'same_meaning': meaning, 'actual_word': row['actual_word'],
                             'notes': row['notes']}
        answers.append(decoded)
    first, second = answers
    groups: dict = collections.defaultdict(lambda: {'items': 0, 'listeners_agree': collections.Counter(),
                                                    'listeners_disagree': 0})
    for item, entry in entries.items():
        group = groups[f"{entry['system']} {entry['kind']}"]
        group['items'] += 1
        if first[item]['heard'] == second[item]['heard']:
            group['listeners_agree'][first[item]['heard']] += 1
        else:
            group['listeners_disagree'] += 1
    return {'sample': 'enriched; not an estimate for the 833 clips', 'groups': dict(groups),
            **{field: categorical([[first[i][field], second[i][field]] for i in entries])
               for field in ('heard', 'same_meaning')},
            'disagreements': [{'item': i, 'A': first[i], 'B': second[i]} for i in entries
                              if any(first[i][f] != second[i][f] for f in ('heard', 'same_meaning'))]}
