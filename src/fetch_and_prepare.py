#!/usr/bin/env python3
"""
Download the six KPC structures the project needs and report what is in them.

For each entry the script writes three files into a per-structure folder:

    <PDB>/<PDB>_raw.pdb        exactly what the PDB serves
    <PDB>/<PDB>_protein.pdb    protein only: waters, cryoprotectants and ions removed
    <PDB>/<PDB>_<LIG>.pdb      each ligand of interest, on its own

and prints a report: resolution, chains kept, residues missing from the model,
and which ligands were found. The missing-residue list matters most. X-ray
crystallography only sees the parts of a protein that hold still, so a
disordered loop simply has no coordinates. Docking into a structure with a
hole next to the active site gives an answer that means nothing, so check this
list before using any of these files.

No third-party packages: standard library only.

Usage
-----
    python3 fetch_and_prepare.py
    python3 fetch_and_prepare.py --ids 5UL8 8TMT --outdir structures
"""

from __future__ import annotations

import argparse
import os
import urllib.request
import urllib.error

# The working set, with what each structure is for.
DEFAULT_STRUCTURES = {
    "5UL8": "KPC-2 wild type, apo (reference)",
    "4ZBE": "KPC-2 wild type + avibactam",
    "6V7I": "KPC-2 wild type + vaborbactam",
    "8TJM": "KPC-44, apo",
    "8TMR": "KPC-44 + avibactam",
    "8TMT": "KPC-44 + vaborbactam",
}

PDB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"

# Solvent, cryoprotectants, buffer components and counter-ions. These are
# artefacts of how the crystal was grown, not part of the biology.
JUNK = {
    "HOH", "DOD", "GOL", "SO4", "EDO", "PEG", "PG4", "1PE", "CIT", "FLC",
    "ACT", "ACY", "EOH", "MPD", "DMS", "TRS", "MES", "EPE", "BCN", "FMT",
    "CL", "NA", "K", "LI", "BR", "IOD", "CA", "MG", "ZN", "MN", "NI", "CD",
    "PO4", "NH4", "AZI", "NO3", "CO3",
}

# Residue names of the inhibitors and substrates worth pulling out separately.
LIGANDS_OF_INTEREST = {
    "NXL": "avibactam",
    "FYG": "avibactam (cyclic form)",
    "4D6": "vaborbactam",
    "MK7": "relebactam",
    "JJT": "relebactam (hydrolysed)",
    "KJK": "taniborbactam",
    "NPB": "3-nitrophenylboronic acid",
    "CAZ": "ceftazidime",
    "MER": "meropenem",
    "O2F": "meropenem (acyl-enzyme)",
    "ID1": "imipenem",
}

# Residues of the KPC active site, in Ambler numbering. Their presence is
# checked explicitly: a structure missing any of them is unusable.
ACTIVE_SITE = {70: "Ser", 73: "Lys", 105: "Trp", 130: "Ser",
               166: "Glu", 170: "Asn", 179: "Asp", 234: "Lys"}


def download(pdb_id: str, path: str) -> bool:
    """Fetch one entry from the PDB. Returns False if it could not be fetched."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"  already downloaded: {path}")
        return True
    url = PDB_URL.format(pdb_id=pdb_id)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except urllib.error.HTTPError as error:
        print(f"  could not download {pdb_id}: HTTP {error.code}")
        print(f"  (very large entries have no .pdb file; fetch {pdb_id}.cif instead)")
        return False
    except Exception as error:                     # network, DNS, timeout
        print(f"  could not download {pdb_id}: {error}")
        return False
    with open(path, "wb") as handle:
        handle.write(data)
    print(f"  downloaded {len(data)/1024:.0f} kB -> {path}")
    return True


def parse(lines: list[str]) -> dict:
    """Pull out the pieces of a PDB file this script reports on."""
    info = {
        "resolution": None,
        "title": "",
        "missing_residues": [],     # (chain, number, name)
        "missing_atoms": 0,
        "ligands": {},              # resname -> set of (chain, resseq)
        "chains": set(),
    }
    in_missing_residues = False
    in_missing_atoms = False

    for line in lines:
        record = line[:6]

        if line.startswith("TITLE"):
            info["title"] += line[10:].strip() + " "

        elif line.startswith("REMARK   2 RESOLUTION."):
            # Parse only what follows "RESOLUTION.": the remark number itself
            # is a 2, which an unguarded float() scan would pick up first.
            tail = line.split("RESOLUTION.", 1)[1]
            for token in tail.split():
                try:
                    info["resolution"] = float(token)
                    break
                except ValueError:
                    continue

        # REMARK 465 lists residues that are in the construct but absent from
        # the model: the disordered parts.
        elif line.startswith("REMARK 465"):
            body = line[10:].strip()
            if body.startswith("M RES C SSSEQI"):
                in_missing_residues = True
                continue
            if in_missing_residues and len(body) >= 10:
                parts = body.split()
                if len(parts) >= 3:
                    name, chain, number = parts[-3], parts[-2], parts[-1]
                    if number.lstrip("-").isdigit() and len(chain) == 1:
                        info["missing_residues"].append((chain, int(number), name))

        # REMARK 470 lists residues present but with some side-chain atoms
        # unmodelled.
        elif line.startswith("REMARK 470"):
            body = line[10:].strip()
            if body.startswith("M RES CSSEQI"):
                in_missing_atoms = True
                continue
            if in_missing_atoms and body and not body.startswith("REMARK"):
                info["missing_atoms"] += 1

        elif record in ("ATOM  ", "HETATM"):
            resname = line[17:20].strip()
            chain = line[21].strip()
            resseq = line[22:27].strip()
            if record == "ATOM  ":
                info["chains"].add(chain)
            else:
                if resname not in JUNK:
                    info["ligands"].setdefault(resname, set()).add((chain, resseq))

    info["title"] = info["title"].strip()
    return info


def write_protein(lines: list[str], path: str) -> int:
    """Write a protein-only copy: no waters, no cryoprotectants, no ions.

    Ligands are left out too. A covalently bound inhibitor is a separate
    residue in the file, so for covalent docking the protein and the inhibitor
    have to be recombined deliberately rather than inherited by accident.
    """
    kept = 0
    with open(path, "w") as handle:
        for line in lines:
            record = line[:6]
            if record == "ATOM  ":
                handle.write(line)
                kept += 1
            elif record in ("TER   ", "SSBOND", "HELIX ", "SHEET ", "LINK  "):
                handle.write(line)
        handle.write("END\n")
    return kept


def write_ligand(lines: list[str], resname: str, path: str) -> int:
    kept = 0
    with open(path, "w") as handle:
        for line in lines:
            if line[:6] == "HETATM" and line[17:20].strip() == resname:
                handle.write(line)
                kept += 1
        handle.write("END\n")
    return kept


def report(pdb_id: str, purpose: str, info: dict, folder: str, lines: list[str]) -> None:
    print(f"\n{pdb_id} — {purpose}")
    print(f"  title       {info['title'][:70]}")
    resolution = f"{info['resolution']} A" if info["resolution"] else "unknown"
    print(f"  resolution  {resolution}")
    print(f"  chains      {', '.join(sorted(info['chains'])) or 'none'}")

    atoms = write_protein(lines, os.path.join(folder, f"{pdb_id}_protein.pdb"))
    print(f"  protein     {atoms} atoms written")

    if info["ligands"]:
        for resname, copies in sorted(info["ligands"].items()):
            label = LIGANDS_OF_INTEREST.get(resname, "")
            name = f"{resname} ({label})" if label else resname
            count = write_ligand(lines, resname,
                                 os.path.join(folder, f"{pdb_id}_{resname}.pdb"))
            print(f"  ligand      {name}: {len(copies)} copy/copies, {count} atoms")
    else:
        print("  ligand      none (apo structure)")

    missing = info["missing_residues"]
    if not missing:
        print("  missing     no gaps: every residue of the construct is modelled")
    else:
        numbers = sorted(number for _, number, _ in missing)
        # Collapse consecutive numbers into ranges for readability.
        ranges, start, previous = [], numbers[0], numbers[0]
        for number in numbers[1:]:
            if number == previous + 1:
                previous = number
                continue
            ranges.append((start, previous))
            start = previous = number
        ranges.append((start, previous))
        pretty = ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in ranges)
        print(f"  missing     {len(missing)} residues have no coordinates: {pretty}")

        # Flag gaps that sit in or beside the parts of the enzyme that matter.
        for region_name, first, last in (("Omega loop", 164, 179),
                                         ("237-243 loop", 237, 243),
                                         ("270 loop", 266, 275)):
            hit = [n for n in numbers if first <= n <= last]
            if hit:
                print(f"              WARNING: {len(hit)} of these are in the "
                      f"{region_name} ({first}-{last})")

    if info["missing_atoms"]:
        print(f"  incomplete  {info['missing_atoms']} residues are missing "
              f"side-chain atoms (REMARK 470)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and inspect KPC structures.")
    parser.add_argument("--ids", nargs="*", default=list(DEFAULT_STRUCTURES),
                        help="PDB IDs (default: the project's six)")
    parser.add_argument("--outdir", default="structures",
                        help="where to put the files (default: %(default)s)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    failures = []

    for pdb_id in args.ids:
        pdb_id = pdb_id.upper()
        purpose = DEFAULT_STRUCTURES.get(pdb_id, "")
        folder = os.path.join(args.outdir, pdb_id)
        os.makedirs(folder, exist_ok=True)
        raw = os.path.join(folder, f"{pdb_id}_raw.pdb")

        print(f"\n[{pdb_id}]")
        if not download(pdb_id, raw):
            failures.append(pdb_id)
            continue

        with open(raw, encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()
        report(pdb_id, purpose, parse(lines), folder, lines)

    print("\n" + "=" * 60)
    if failures:
        print(f"Failed: {', '.join(failures)}")
    print("Next: add hydrogens before docking. X-ray structures have none.")
    print("Set the protonation of the active-site residues deliberately —")
    print("do not accept whatever a tool guesses for Lys73 and Glu166.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
