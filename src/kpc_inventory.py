#!/usr/bin/env python3
"""
Build a structural inventory of KPC beta-lactamase entries from an RCSB PDB
custom tabular report.

Motivation
----------
The RCSB custom report has no "mutations" field, and the free-text entry titles
are inconsistent: some depositions name the substitution ("D179N variant"),
some mention it only in the primary citation, and some do not declare it at
all. Rather than trust the annotation, this script derives substitutions
directly from the deposited polymer sequences by aligning each one against a
wild-type KPC-2 reference and reporting the differences in Ambler numbering.

Input
-----
A CSV exported from https://www.rcsb.org/search -> Tabular Reports -> Custom
Report, containing at least the columns:

    Entry ID, Experimental Method, Release Date, PDB ID,
    Refinement Resolution (A), DOI, Title, Publication Year,
    Average B Factor, R Free, Structure Title,
    Sequence, Polymer Entity Sequence Length,
    Ligand ID, Ligand Name, Ligand SMILES, Ligand of Interest

The export puts one row per entry and additional rows for each further ligand
or polymer entity, with the leading columns left blank. Those continuation
rows are folded back into the preceding entry.

Output
------
A CSV with one row per entry:

    PDB, type, mutations_core_Ambler, ligands, resolution_A, R_free,
    avg_B, year, paper, doi, title

where `type` is one of:

    WT                 no substitution in the folded core
    clinical           carries a substitution reported in clinical isolates
    lab                carries only engineered substitutions (E166Q, N170A, ...)
    mixed/other        substitutions that fall in neither list
    construct-variant  so many differences that the construct itself differs
    non-KPC            a different class A enzyme (CTX-M, SHV, ...) or no protein

Usage
-----
    python3 kpc_inventory.py report.csv -o kpc_structures.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter

# --------------------------------------------------------------------------
# Ambler numbering
# --------------------------------------------------------------------------
# Class A beta-lactamases are numbered by the Ambler (ABL) scheme rather than
# by position in the deposited construct. For KPC-2 the mapping from the index
# in the 5UL8 sequence to the Ambler number is a constant offset, verified
# against six independent anchors:
#
#     SSFK      -> S70  (catalytic serine, S-X-X-K motif)  offset +5
#     ...K73    -> K73                                     offset +5
#     VPWSPISEK -> W105                                    offset +5
#     QYSDNAAAN -> S130 (SDN loop)                         offset +5
#     DRWELEL   -> E166 (general base, Omega loop)         offset +5
#     GDKTGT    -> K234 (KTG motif)                        offset +5
#
# The offset changes to +6 towards the C-terminus: H274, confirmed by the
# KPC-3 H274Y substitution (compare 5UL8 with 6QWD), sits at index 268. One
# numbering position is therefore skipped between 243 and 274, which is the
# usual class A discontinuity. The breakpoint below reproduces that.
AMBLER_BREAK_INDEX = 247  # last index still using the +5 offset


def ambler(index: int) -> int:
    """Map a 0-based index in the reference sequence to an Ambler number."""
    return index + 5 if index <= AMBLER_BREAK_INDEX else index + 6


# Only substitutions inside the folded core are reported. Outside this window
# the differences are expression artefacts, not biology: purification tags
# (MGSSHHHHHHSSGLVPRGSH), signal peptides (MSLYRRLVLLSCLSWPLAGFSA) and
# different construct start points.
CORE_FIRST, CORE_LAST = 28, 278

# Substitutions reported in clinical isolates. D179Y/D179N (Omega loop) and
# the KPC-3 / KPC-4 defining changes are the ones relevant to ceftazidime-
# avibactam resistance.
CLINICAL = {
    "D179N", "D179Y", "D179A", "D179Q",
    "R164S", "R164H",
    "H274Y",                 # KPC-3
    "P104R", "V240G",        # KPC-4
    "T243M", "S130G", "L169P",
}

# Substitutions engineered for mechanistic work. E166Q and N170A are
# deacylation-deficient mutants used to trap acyl-enzyme complexes; such
# structures show a covalent intermediate that a wild-type enzyme would have
# already hydrolysed, so they must not be treated as wild type.
LABORATORY = {
    "E166Q", "N170A", "S70G", "S70X", "T215P", "F72Y", "G89D",
    "L26S", "G175S",
}

# Cryoprotectants, buffer components and counter-ions. Present in almost every
# entry and never the ligand of interest.
ADDITIVES = {
    "GOL", "SO4", "EDO", "PEG", "CIT", "ACT", "ACY", "CL", "NA", "LI", "PO4",
    "BCN", "EOH", "MA4", "NH4", "K", "CA", "MG", "ZN", "DMS", "TRS", "MES",
    "IOD", "BR",
}

# Chemical component IDs worth naming in the output.
LIGAND_NAMES = {
    "NXL": "avibactam",
    "FYG": "avibactam (cyclic form)",
    "4D6": "vaborbactam",
    "MK7": "relebactam",
    "JJT": "relebactam (hydrolysed)",
    "KJK": "taniborbactam",
    "QNA": "QPX7728",
    "RM9": "QPX7728",
    "ZXM": "S02030",
    "NPB": "3-NPBA",
    "CAZ": "ceftazidime",
    "CEF": "cefotaxime",
    "MER": "meropenem",
    "O2F": "meropenem (acyl-enzyme)",
    "8YL": "meropenem (hydrolysed)",
    "ID1": "imipenem",
    "8YF": "imipenem (hydrolysed)",
}

REFERENCE_PDB = "5UL8"  # apo KPC-2 at 1.15 A, used as the wild-type reference

# Alignment scores. The sequences compared here are near-identical, so the
# exact values matter little; end gaps are free so that tags and different
# construct boundaries are not scored as differences.
MATCH, MISMATCH, GAP = 2, -1, -3

MIN_PROTEIN_LENGTH = 200
KPC_IDENTITY_THRESHOLD = 0.90   # above this, treat the entity as KPC
CLASS_A_IDENTITY_THRESHOLD = 0.35
MAX_CORE_SUBSTITUTIONS = 6      # above this, the construct itself differs

# Motifs that identify a class A beta-lactamase polymer entity.
KTG_MOTIFS = ("GDKTGT", "GDKTGS", "ADKTGA", "VGDKTG")


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------
def read_report(path: str) -> list[dict]:
    """Read the RCSB custom report, folding continuation rows into entries."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))

    # Row 0 is a group header spanning several columns; row 1 holds the real
    # column names.
    header = rows[1]
    col = {name: i for i, name in enumerate(header)}
    i_seq = col["Sequence"]
    i_lig_id = col["Ligand ID"]
    i_lig_name = col["Ligand Name"]

    entries: list[dict] = []
    current: dict | None = None

    for row in rows[2:]:
        if not any(cell.strip() for cell in row):
            continue
        row = row + [""] * (len(header) - len(row))

        if row[0].strip():
            current = {
                "id": row[0].strip(),
                "method": row[col["Experimental Method"]],
                "released": row[col["Release Date"]],
                "resolution": row[col["Refinement Resolution (Å)"]],
                "doi": row[col["DOI"]],
                "paper": row[col["Title"]],
                "year": row[col["Publication Year"]],
                "avg_b": row[col["Average B Factor"]],
                "r_free": row[col["R Free"]],
                "title": row[col["Structure Title"]],
                "sequences": [],
                "ligands": [],
            }
            entries.append(current)

        if current is None:
            continue
        if row[i_seq].strip():
            current["sequences"].append(row[i_seq].strip())
        if row[i_lig_id].strip():
            current["ligands"].append(
                (row[i_lig_id].strip(), row[i_lig_name].strip())
            )

    return entries


# --------------------------------------------------------------------------
# Alignment
# --------------------------------------------------------------------------
def align(ref: str, query: str) -> list[tuple[int | None, int | None]]:
    """Needleman-Wunsch alignment with free end gaps.

    Returns a list of (reference index, query index) pairs; None on either
    side marks a gap. End gaps are free, so purification tags and truncated
    termini do not appear as differences.
    """
    n, m = len(ref), len(query)
    score = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        row, prev, tr = score[i], score[i - 1], trace[i]
        ref_residue = ref[i - 1]
        for j in range(1, m + 1):
            diagonal = prev[j - 1] + (MATCH if ref_residue == query[j - 1] else MISMATCH)
            up = prev[j] + GAP
            left = row[j - 1] + GAP
            if diagonal >= up and diagonal >= left:
                row[j], tr[j] = diagonal, 0
            elif up >= left:
                row[j], tr[j] = up, 1
            else:
                row[j], tr[j] = left, 2

    # Free end gaps: start the traceback from the best cell in the last row or
    # column rather than from the bottom-right corner.
    best_i, best_j, best = n, m, score[n][m]
    for i in range(n + 1):
        if score[i][m] > best:
            best, best_i, best_j = score[i][m], i, m
    for j in range(m + 1):
        if score[n][j] > best:
            best, best_i, best_j = score[n][j], n, j

    i, j = best_i, best_j
    pairs: list[tuple[int | None, int | None]] = []
    while i > 0 and j > 0:
        step = trace[i][j]
        if step == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif step == 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    return pairs[::-1]


def tandem_duplication(ref: str, query: str, min_length: int = 12) -> str | None:
    """Detect a segment repeated in the query but present once in the reference.

    KPC-44 carries a tandem duplication of a segment near the active-site
    loops. Because the duplicated copy replaces the residues that would
    otherwise follow it, a plain alignment scores it as a run of C-terminal
    substitutions rather than as an insertion, which would otherwise be
    reported as a long and meaningless mutation list. Detecting the repeat
    explicitly keeps that case honest.
    """
    for length in range(min(60, len(query) // 2), min_length - 1, -1):
        for start in range(len(query) - 2 * length + 1):
            segment = query[start:start + length]
            if query.count(segment) >= 2 and ref.count(segment) <= 1:
                return segment
    return None


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------
def pick_protein(entry: dict) -> str | None:
    """Return the beta-lactamase entity of an entry, if it has one.

    Some entries hold more than one polymer: 3E2K and 3E2L, for example, are
    complexes of KPC-2 with the beta-lactamase inhibitor protein BLIP.
    """
    candidates = [
        seq for seq in entry["sequences"]
        if len(seq) >= MIN_PROTEIN_LENGTH
        and any(motif in seq for motif in KTG_MOTIFS)
    ]
    return max(candidates, key=len) if candidates else None


def named_ligands(entry: dict) -> list[str]:
    """Ligands that are not crystallisation additives, named where known."""
    out = []
    for ligand_id, ligand_name in entry["ligands"]:
        if ligand_id in ADDITIVES:
            continue
        out.append(LIGAND_NAMES.get(ligand_id, f"{ligand_id}:{ligand_name[:40]}"))
    # Preserve order, drop duplicates.
    return list(dict.fromkeys(out))


def classify(entry: dict, reference: str) -> dict:
    """Annotate one entry with its substitutions and its type."""
    protein = pick_protein(entry)
    if protein is None:
        entry.update(type="non-KPC", identity="", mutations=[], note="no protein entity")
        return entry

    pairs = align(reference, protein)
    matched = aligned = 0
    substitutions: list[str] = []
    insertions = 0

    for ref_index, query_index in pairs:
        if ref_index is not None and query_index is not None:
            aligned += 1
            if reference[ref_index] == protein[query_index]:
                matched += 1
            else:
                substitutions.append(
                    f"{reference[ref_index]}{ambler(ref_index)}{protein[query_index]}"
                )
        elif ref_index is None:
            insertions += 1

    identity = matched / aligned if aligned else 0.0
    entry["identity"] = round(100 * identity, 1)

    if identity < KPC_IDENTITY_THRESHOLD:
        entry.update(
            type="non-KPC",
            mutations=[],
            note="class A, not KPC" if identity > CLASS_A_IDENTITY_THRESHOLD else "unrelated protein",
        )
        return entry

    repeat = tandem_duplication(reference, protein)
    if repeat:
        entry.update(
            type="clinical",
            mutations=[],
            note=f"tandem duplication of {len(repeat)} residues ({repeat[:15]}...)",
        )
        return entry

    core = [
        sub for sub in substitutions
        if CORE_FIRST <= int(re.search(r"\d+", sub).group()) <= CORE_LAST
    ]

    if insertions or len(core) > MAX_CORE_SUBSTITUTIONS:
        entry_type = "construct-variant"
    elif not core:
        entry_type = "WT"
    elif any(sub in CLINICAL for sub in core):
        entry_type = "clinical"
    elif all(sub in LABORATORY for sub in core):
        entry_type = "lab"
    else:
        entry_type = "mixed/other"

    entry.update(type=entry_type, mutations=core, note="")
    return entry


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("report", help="CSV exported from the RCSB custom report")
    parser.add_argument("-o", "--output", default="kpc_structures.csv",
                        help="where to write the inventory (default: %(default)s)")
    parser.add_argument("--reference", default=REFERENCE_PDB,
                        help="PDB ID to use as wild type (default: %(default)s)")
    args = parser.parse_args()

    entries = read_report(args.report)
    if not entries:
        print("No entries found. Is this an RCSB custom report?", file=sys.stderr)
        return 1

    reference_entry = next((e for e in entries if e["id"] == args.reference), None)
    if reference_entry is None:
        print(f"Reference {args.reference} is not in this report. Export it or "
              f"pass --reference with an apo wild-type entry.", file=sys.stderr)
        return 1
    reference = pick_protein(reference_entry)
    if reference is None:
        print(f"Reference {args.reference} has no beta-lactamase entity.", file=sys.stderr)
        return 1

    for entry in entries:
        classify(entry, reference)

    order = {"clinical": 0, "WT": 1, "lab": 2, "mixed/other": 3,
             "construct-variant": 4, "non-KPC": 5}
    entries.sort(key=lambda e: (order[e["type"]], e["id"]))

    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "PDB", "type", "mutations_core_Ambler", "ligands", "resolution_A",
            "R_free", "avg_B", "year", "paper", "doi", "title", "note",
        ])
        for entry in entries:
            writer.writerow([
                entry["id"],
                entry["type"],
                ";".join(entry["mutations"]),
                ";".join(named_ligands(entry)),
                entry["resolution"],
                entry["r_free"],
                entry["avg_b"],
                entry["year"],
                entry["paper"][:90],
                entry["doi"],
                entry["title"],
                entry["note"],
            ])

    counts = Counter(entry["type"] for entry in entries)
    print(f"{len(entries)} entries -> {args.output}")
    for entry_type, count in counts.most_common():
        print(f"  {entry_type:18s} {count:3d}")

    print("\nClinical variants:")
    for entry in entries:
        if entry["type"] != "clinical":
            continue
        label = ",".join(entry["mutations"]) or entry["note"]
        print(f"  {entry['id']:6s} {label:46s} "
              f"{entry['resolution']:>6s} A  {';'.join(named_ligands(entry))}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
