#!/usr/bin/env python3
"""
Ask whether the KPC-44 active site actually differs from the wild-type one.

Why this runs before any docking
--------------------------------
The project predicts which inhibitor survives a mutation by scoring it against
the mutated enzyme. That only works if the mutated enzyme presents a measurably
different pocket. In KPC-44 the change is a 15-residue duplication in the
270-loop, and in every deposited KPC-44 structure that loop is disordered:
it has no coordinates. So the part that causes the resistance is invisible.

The question is therefore whether the loop drags the *visible* part of the
pocket with it. If the active-site residues have moved, docking has something
to detect. If the two pockets superimpose to within experimental noise, no
rigid docking method can tell them apart, and that has to be known now.

Residue numbering, and why this script ignores it
-------------------------------------------------
Depositors do not agree on how to number KPC. Some use the Ambler scheme,
some number sequentially from the start of their own construct, and the
Ambler scheme itself skips a position in the C-terminal third - which not
every depositor applies in the same place. Pairing residue 70 of one
structure with residue 70 of another therefore compares the wrong pairs, and
produces a failed fit that masquerades as an enormous conformational change:
every residue moves by about the same distance, including ones that cannot
have moved at all.

So this script does not trust the numbering for anything structural. It pairs
residues by aligning the two sequences, which is immune to any numbering
convention and handles insertions and deletions by leaving them unpaired. The
deposited numbers are used only at the end, to print Ambler labels, and that
mapping is anchored on the catalytic serine found by its sequence motif rather
than assumed.

The fit itself rejects outliers: it superimposes on everything, discards the
pairs that fit worst, and refits. This is what makes "the loop moved" a
meaningful statement - the rigid body of the protein defines the frame, and
the loop is then measured against it.

Requires numpy:  pip install numpy

Usage
-----
    python3 compare_pockets.py
    python3 compare_pockets.py --structures structures
"""

from __future__ import annotations

import argparse
import os
import sys

try:
    import numpy as np
except ImportError:
    sys.exit("This script needs numpy. Install it with:  pip install numpy")

PAIRS = [
    ("8TJM", "5UL8", "apo enzyme"),
    ("8TMR", "4ZBE", "avibactam complex"),
    ("8TMT", "6V7I", "vaborbactam complex"),
]

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}

# Pocket-lining positions in Ambler numbering, with the role of each.
ROLES = {
    70: "catalytic serine", 73: "catalytic lysine", 104: "", 105: "pocket wall",
    130: "SDN loop", 132: "SDN loop", 166: "general base", 167: "Omega loop",
    170: "Omega loop", 216: "", 234: "KTG motif", 235: "KTG motif",
    236: "KTG motif", 237: "240-loop", 238: "240-loop", 239: "240-loop",
    240: "240-loop", 241: "240-loop", 242: "240-loop", 243: "240-loop",
}

# Motifs used to locate Ambler numbering in a sequence. Each maps the first
# residue of the motif to a known Ambler number. SSFK is the S-x-x-K motif
# around the catalytic serine; DRWELEL brackets the general base E166.
ANCHORS = [("SSFK", 70), ("DRWELEL", 163), ("QYSDNAAAN", 127), ("GDKTGT", 232)]

NOISE = 0.5
REAL = 1.0
OUTLIER_CUTOFF = 2.0     # A; pairs worse than this are dropped before refitting
REFIT_CYCLES = 3
MAX_SANE_CORE_RMSD = 1.5

# Alignment scores. The two sequences are near-identical, so these matter
# little; free end gaps keep tags and ragged termini from being penalised.
MATCH, MISMATCH, GAP = 2, -1, -3


def read_residues(path: str) -> list[tuple[int, str, np.ndarray]]:
    """(deposited number, residue name, CA coordinate), ordered by number."""
    seen: dict[int, tuple[str, np.ndarray]] = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line[:6] != "ATOM  " or line[12:16].strip() != "CA":
                continue
            if line[21] not in ("A", " ") or line[16] not in (" ", "A"):
                continue
            try:
                number = int(line[22:26])
            except ValueError:
                continue
            if number in seen:
                continue
            seen[number] = (
                line[17:20].strip().upper(),
                np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]),
            )
    return [(n, seen[n][0], seen[n][1]) for n in sorted(seen)]


def one_letter(residues) -> str:
    return "".join(THREE_TO_ONE.get(name, "X") for _, name, _ in residues)


def ambler_map(residues, sequence: str) -> dict[int, int] | None:
    """Map each deposited residue number to its Ambler number.

    Anchored on a sequence motif rather than on the deposited numbering, so it
    is correct whatever convention the depositor used. Only positions in the
    same unbroken numbering run as the anchor are mapped, which covers the
    whole active site.
    """
    for motif, ambler_first in ANCHORS:
        position = sequence.find(motif)
        if position == -1 or sequence.count(motif) != 1:
            continue
        anchor_number = residues[position][0]
        offset = ambler_first - anchor_number
        return {number: number + offset for number, _, _ in residues}
    return None


def align(a: str, b: str) -> list[tuple[int, int]]:
    """Needleman-Wunsch with free end gaps; returns matched index pairs only."""
    n, m = len(a), len(b)
    score = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        row, prev, tr, ai = score[i], score[i - 1], trace[i], a[i - 1]
        for j in range(1, m + 1):
            diagonal = prev[j - 1] + (MATCH if ai == b[j - 1] else MISMATCH)
            up, left = prev[j] + GAP, row[j - 1] + GAP
            if diagonal >= up and diagonal >= left:
                row[j], tr[j] = diagonal, 0
            elif up >= left:
                row[j], tr[j] = up, 1
            else:
                row[j], tr[j] = left, 2
    best_i, best_j, best = n, m, score[n][m]
    for i in range(n + 1):
        if score[i][m] > best:
            best, best_i, best_j = score[i][m], i, m
    for j in range(m + 1):
        if score[n][j] > best:
            best, best_i, best_j = score[n][j], n, j
    i, j, pairs = best_i, best_j, []
    while i > 0 and j > 0:
        step = trace[i][j]
        if step == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def kabsch(mobile: np.ndarray, target: np.ndarray):
    mobile_centre, target_centre = mobile.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - mobile_centre).T @ (target - target_centre))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rotation, target_centre - rotation @ mobile_centre


def fit_with_outlier_rejection(mobile: np.ndarray, target: np.ndarray):
    """Superimpose, drop the worst-fitting pairs, repeat. Returns the transform,
    the RMSD over the pairs kept, and how many were kept."""
    keep = np.ones(len(mobile), dtype=bool)
    rotation, translation = kabsch(mobile, target)
    for _ in range(REFIT_CYCLES):
        moved = (rotation @ mobile.T).T + translation
        distances = np.linalg.norm(moved - target, axis=1)
        new_keep = distances <= OUTLIER_CUTOFF
        if new_keep.sum() < 50 or (new_keep == keep).all():
            break
        keep = new_keep
        rotation, translation = kabsch(mobile[keep], target[keep])
    moved = (rotation @ mobile[keep].T).T + translation
    rmsd = float(np.sqrt(((moved - target[keep]) ** 2).sum(axis=1).mean()))
    return rotation, translation, rmsd, int(keep.sum())


def compare(mutant_id: str, wt_id: str, description: str, root: str) -> None:
    print(f"\n{'=' * 68}")
    print(f"{mutant_id} (KPC-44) vs {wt_id} (wild type) - {description}")
    print(f"{'=' * 68}")

    paths = {k: os.path.join(root, k, f"{k}_protein.pdb") for k in (mutant_id, wt_id)}
    for name, path in paths.items():
        if not os.path.exists(path):
            print(f"  missing {path} - run fetch_and_prepare.py first")
            return

    mutant = read_residues(paths[mutant_id])
    wild = read_residues(paths[wt_id])
    mutant_seq, wild_seq = one_letter(mutant), one_letter(wild)
    print(f"  residues modelled   {mutant_id} {len(mutant)}, {wt_id} {len(wild)}")

    pairs = align(mutant_seq, wild_seq)
    identical = sum(1 for i, j in pairs if mutant_seq[i] == wild_seq[j])
    print(f"  aligned             {len(pairs)} residues paired, "
          f"{identical / len(pairs):.0%} identical")
    print(f"  unpaired            {len(mutant) - len(pairs)} in {mutant_id}, "
          f"{len(wild) - len(pairs)} in {wt_id}"
          f"   (insertions, deletions and disordered ends)")

    numbering = ambler_map(wild, wild_seq)
    if numbering is None:
        print(f"  WARNING: could not locate an anchor motif in {wt_id};")
        print("           Ambler labels below fall back to deposited numbering")
        numbering = {number: number for number, _, _ in wild}
    elif any(numbering[n] != n for n, _, _ in wild):
        shift = next(numbering[n] - n for n, _, _ in wild)
        print(f"  numbering           {wt_id} is offset by {shift:+d} from Ambler; "
              f"corrected")
    else:
        print(f"  numbering           {wt_id} already matches Ambler")

    rotation, translation, rmsd, kept = fit_with_outlier_rejection(
        np.array([mutant[i][2] for i, _ in pairs]),
        np.array([wild[j][2] for _, j in pairs]),
    )
    print(f"  fitted on           {kept} of {len(pairs)} pairs "
          f"(worst-fitting dropped)")
    print(f"  core RMSD           {rmsd:.2f} A")

    if rmsd > MAX_SANE_CORE_RMSD:
        print(f"\n  FIT FAILED: {rmsd:.2f} A is too large for two structures of the")
        print("  same protein even after outlier rejection. Something is wrong with")
        print("  the input files. Nothing below would be meaningful.")
        return

    by_ambler = {}
    for i, j in pairs:
        by_ambler[numbering.get(wild[j][0], wild[j][0])] = (i, j)

    print("\n  Pocket residues - how far each one moved:")
    measured = []
    for ambler in sorted(ROLES):
        if ambler not in by_ambler:
            print(f"    {ambler:>4}  not present in both structures")
            continue
        i, j = by_ambler[ambler]
        position = rotation @ mutant[i][2] + translation
        distance = float(np.linalg.norm(position - wild[j][2]))
        measured.append((distance, ambler))
        changed = "" if mutant[i][1] == wild[j][1] else f" [{wild[j][1]}->{mutant[i][1]}]"
        flag = "<-- real shift" if distance >= REAL else (
               "<-- borderline" if distance >= NOISE else "")
        print(f"    {ambler:>4} {wild[j][1]}  {distance:5.2f} A  {flag:<15}"
              f" {ROLES[ambler]}{changed}")

    everywhere = sorted(
        ((float(np.linalg.norm(rotation @ mutant[i][2] + translation - wild[j][2])),
          numbering.get(wild[j][0], wild[j][0]), wild[j][1]) for i, j in pairs),
        reverse=True,
    )
    print("\n  Largest differences anywhere:")
    for distance, ambler, name in everywhere[:8]:
        print(f"    {ambler:>4} {name}  {distance:5.2f} A  {ROLES.get(ambler, '')}")

    if measured:
        biggest, where = max(measured)
        print()
        if biggest >= REAL:
            print(f"  VERDICT: the pocket really does differ - largest shift "
                  f"{biggest:.2f} A at residue {where}.")
            print("           Rigid docking has a difference to detect.")
        elif biggest >= NOISE:
            print(f"  VERDICT: borderline - largest shift {biggest:.2f} A.")
            print("           Within the range two crystals of the same protein can")
            print("           differ by. Treat any docking difference with care.")
        else:
            print(f"  VERDICT: the two pockets are the same within noise "
                  f"({biggest:.2f} A).")
            print("           Rigid docking CANNOT distinguish these enzymes.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare KPC-44 and wild-type pockets.")
    parser.add_argument("--structures", default="structures",
                        help="folder written by fetch_and_prepare.py (default: %(default)s)")
    args = parser.parse_args()
    for mutant_id, wt_id, description in PAIRS:
        compare(mutant_id, wt_id, description, args.structures)
    print(f"\n{'=' * 68}")
    print("How to read this")
    print("  Below 0.5 A  the same to within the accuracy of the experiment.")
    print("  Above 1.0 A  something genuinely moved.")
    print("  In between   real but small; do not build an argument on it alone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
