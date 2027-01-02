"""Analyse returned Phase 1 listener files (docs/phase1_pilot_protocol.md). Runs no model.

Every output goes inside private_outputs/ and nothing is ever overwritten.

Usage (from the repo root, D = private_outputs/faithful_asr/pilot_v1/analysis):
    python experiments/phase1_audit.py agreement --a A.csv --b B.csv [--key KEY.csv] --out D/first_pass
    python experiments/phase1_audit.py score --a A.csv --b B.csv --adjudication FILLED.csv --key KEY.csv \\
        --split test.jsonl --system turbo=P.json --system flex=P.json --system kili=P.json --out D/score.json
    python experiments/phase1_audit.py labels --a A.csv --b B.csv --adjudication FILLED.csv --out D/labels.csv
    python experiments/phase1_audit.py categories --labels FILLED_LABELS.csv (plus the options of `score`)
    python experiments/phase1_audit.py compare --judge j1=SHEET.csv --judge j2=SHEET.csv \\
        --comparison-key CK.csv --key KEY.csv --split test.jsonl --first turbo --second flex --out D/cmp.json
    python experiments/phase1_audit.py suffix --a A.csv --b B.csv --key key.csv --out D/suffix.json

KEY.csv is the frozen selection: item, clip_id, inclusion_probability.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tanglish_asr import listener_audit  # noqa: E402
from tanglish_asr.listening import read_sheet, write_sheet  # noqa: E402
from tanglish_asr.whisper_data import read_split  # noqa: E402

PRIVATE = ROOT / 'private_outputs'


def named(values: list[str]) -> dict:
    pairs = [value.partition('=') for value in values]
    result = {name: Path(path) for name, _, path in pairs}
    if len(result) != len(values) or not all(name and path for name, _, path in pairs):
        raise ValueError(f'expected distinct NAME=PATH arguments, got {values}')
    return result


def new_output(path: Path) -> Path:
    if not path.resolve().is_relative_to(PRIVATE.resolve()):
        raise ValueError(f'{path}: outputs must be inside {PRIVATE}')
    if path.exists():
        raise ValueError(f'{path} already exists; not overwriting it')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_report(path: Path, report: dict) -> None:
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, options in (('agreement', ('a', 'b', 'out')),
                          ('score', ('a', 'b', 'adjudication', 'key', 'split', 'out')),
                          ('labels', ('a', 'b', 'adjudication', 'out')),
                          ('categories', ('a', 'b', 'adjudication', 'labels', 'key', 'split', 'out')),
                          ('compare', ('comparison-key', 'key', 'split', 'out')),
                          ('suffix', ('a', 'b', 'key', 'out'))):
        command = commands.add_parser(name)
        for option in options:
            command.add_argument(f'--{option}', required=True, type=Path)
        if name == 'agreement':
            command.add_argument('--key', type=Path, help='expected items; leave out for practice files')
        if name in ('score', 'categories'):
            command.add_argument('--system', action='append', required=True, metavar='NAME=PATH')
        if name == 'compare':
            command.add_argument('--judge', action='append', required=True, metavar='ID=PATH')
            command.add_argument('--first', required=True, help='system given to `study tasks` as --a')
            command.add_argument('--second', required=True, help='system given to `study tasks` as --b')
    args = parser.parse_args(argv)

    if args.command == 'agreement':
        out = new_output(args.out / 'agreement.json')
        queue_path = new_output(args.out / 'adjudication.csv')
        items = [row['item'] for row in read_sheet(args.key)] if args.key else None
        a, b = listener_audit.read_listeners(read_sheet(args.a), read_sheet(args.b), items)
        report, queue = listener_audit.agreement(a, b)
        write_report(out, report)
        if queue:
            write_sheet(queue_path, queue)
        print(f"{report['items']} items, blank A {len(report['blank']['A'])} B {len(report['blank']['B'])}, "
              f'{len(queue)} to adjudicate; see {args.out}')
        return
    out = new_output(args.out)
    if args.command in ('labels', 'score', 'categories'):
        a, b = listener_audit.read_listeners(read_sheet(args.a), read_sheet(args.b))
        adjudication = read_sheet(args.adjudication)
    if args.command == 'labels':
        write_sheet(out, listener_audit.label_sheet(a, b, adjudication))
        print(f'wrote {out}')
        return
    if args.command in ('score', 'categories'):
        systems = {name: json.loads(path.read_text(encoding='utf-8')) for name, path in named(args.system).items()}
        key, split = read_sheet(args.key), read_split(args.split)
        if args.command == 'score':
            report = listener_audit.score(a, b, adjudication, key, split, systems)
        else:
            report = listener_audit.category_report(a, b, adjudication, read_sheet(args.labels), key, split, systems)
    elif args.command == 'compare':
        sheets = {judge: read_sheet(path) for judge, path in named(args.judge).items()}
        report = listener_audit.comparison_summary(sheets, read_sheet(args.comparison_key), read_sheet(args.key),
                                                   read_split(args.split), args.first, args.second)
    else:
        report = listener_audit.suffix_summary(read_sheet(args.a), read_sheet(args.b), read_sheet(args.key))
    write_report(out, report)
    print(f'wrote {out}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(f'error: {error!r}')
