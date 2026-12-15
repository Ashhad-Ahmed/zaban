"""Evaluate English to Urdu with a tab separated English/reference Urdu file."""
import argparse

import sacrebleu

from pipeline import Pipe, normalize_ur


def report(label, predictions, references):
    print(f"{label} BLEU: {sacrebleu.corpus_bleu(predictions, [references]).score:.2f}")
    print(f"{label} chrF: {sacrebleu.corpus_chrf(predictions, [references]).score:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tsv", help="UTF-8 file: English<TAB>reference Urdu per line")
    parser.add_argument("--compare", action="store_true", help="also score cross-script beam selection")
    args = parser.parse_args()

    with open(args.tsv, encoding="utf-8") as handle:
        rows = [line.rstrip("\n").split("\t", 1) for line in handle if "\t" in line]
    if not rows:
        parser.error("The file needs at least one English<TAB>Urdu line.")
    source = [row[0] for row in rows]
    reference = [normalize_ur(row[1]) for row in rows]
    pipe = Pipe()

    if not args.compare:
        baseline = [normalize_ur(value) for start in range(0, len(source), 16)
                    for value in pipe.en_ur(source[start:start + 16])]
        print(f"Sentences: {len(source)}")
        report("Baseline", baseline, reference)
        return

    choices = [[normalize_ur(value) for value in row]
               for start in range(0, len(source), 16)
               for row in pipe.en_ur(source[start:start + 16], 3)]
    pipe._drop_mt()
    roman = [value for start in range(0, len(source), 16)
             for value in pipe.en_roman(source[start:start + 16])]
    selected = [pipe._choose_urdu(row, value) for row, value in zip(choices, roman)]
    baseline = [row[0] for row in choices]
    assisted = [row[index] for row, index in zip(choices, selected)]
    print(f"Sentences: {len(source)}")
    print(f"Changed by cross-script check: {sum(index != 0 for index in selected)}")
    report("Baseline", baseline, reference)
    report("Cross-script", assisted, reference)


if __name__ == "__main__":
    main()
