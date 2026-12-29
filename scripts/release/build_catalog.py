#!/usr/bin/env python3
"""Compile the material bundles that may be handed on into one folder of cards for a release.

    scripts/release/build_catalog.py <commit> <a frankensim that runs on this computer> <new folder>

The folder then holds one `<name>.fsmcdpk` for each bundle of data/matdb/seed-v1 whose basis in data/matdb/SOURCES.tsv
is a licence, the public domain, a permission, this repository's own work, or numbers taken as facts with their citation
(the owner's decision of 28 December 2026: the card and the table then say that no licence is known). Two tables come
with them: CATALOG.tsv with the properties, the licence and the citation of every card, and LEFT_OUT.tsv with the reason
for every other bundle.
The data come from <commit>. Any version of the program that knows `material compile` gives the same cards, so one
folder serves the archives of all systems: `pack_cli.sh` takes it as its fifth argument.

A bundle with a thermal conductivity or a Young's modulus becomes a card with its name as the state, so that a short
file can say `material <name>`. The rest are property tables for `discover`.
"""
import io
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEED = "data/matdb/seed-v1"
FACTS = "facts-with-citation"
MAY_BE_HANDED_ON = ("licensed", "public-domain", "permission", "own-work", FACTS)
NO_LICENCE = "no licence is known"
# `material check` prints this line of a card as its terms.
TERMS = re.compile(r"^(redistribution\tpermitted\t.*?)[. ]*$", re.M)
WHY_NOT = {
    "not-established": "no licence; the bundle stays in the public repository only",
}
HOW_TO_USE = """\
# The numbers of a card: frankensim material check catalog/<name>.fsmcdpk
# To use one in a short file, write its whole name: `material <name>`. If its file lies in `materials`, beside the
# program or in your own folder, some words of the name are enough.
# "no licence is known": the numbers were taken as facts, with their citation. Nobody has given a licence for them.
"""
NAMED = {"thermal-conductivity", "young-modulus"}  # what a short file asks a card for
# Everything with those properties is a solid, except these.
FLUID = re.compile(r"liquid|gas|vapor|steam|aqueous|water|glycol|oil|air|nitrogen|oxygen|hydrogen|helium|argon|transport")
PHASE = {
    "argon-transport-lemmon2004": "gas",
    "carbon-dioxide-transport-laesecke2017-huber2016": "gas",
    "helium-transport-hurly-mehl2007": "gas",
    "lead-liquid-transport-nasa-cr144016": "liquid",
    "nasa-cr-115153-water-ethylene-glycol": "liquid",
    "neon-transport-kestin1984": "gas",
    "nitrogen-transport-lemmon2004": "gas",
    "nitrogen-transport-svehla1995": "gas",
    "oxygen-transport-lemmon2004": "gas",
    "polyurethane-helium-49p02-nist-thermal-reference": "solid",
    "sulfur-hexafluoride-transport-quinones2012-assael2012": "gas",
    "water-liquid-iapws-sr6-08": "liquid",
    "water-vapor-transport-iapws2008-2011": "gas",
}


def rows(text):
    return [line.split("\t") for line in text.splitlines() if line and not line.startswith("#")]


def phase(name):
    if name in PHASE:
        return PHASE[name]
    words = name.replace("-percent-water-", "-").replace("-oxygen-free-", "-").split("-")
    if any(FLUID.fullmatch(word) for word in words):
        sys.exit(f"build_catalog: is {name} a solid, a liquid or a gas? Add it to PHASE")
    return "solid"


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    repo = Path(__file__).resolve().parents[2]
    git = lambda *words: subprocess.run(["git", *words], cwd=repo, check=True, stdout=subprocess.PIPE).stdout
    commit = git("rev-parse", "--verify", f"{sys.argv[1]}^{{commit}}").decode().strip()
    program, out = str(Path(sys.argv[2]).resolve()), Path(sys.argv[3]).resolve()
    out.mkdir()
    head, *table = rows(git("show", f"{commit}:data/matdb/SOURCES.tsv").decode())
    sources = [dict(zip(head, row)) for row in table]
    left_out, taken = [], []
    for source in sources:
        if source["basis"] not in MAY_BE_HANDED_ON:
            left_out.append((source["source_id"], WHY_NOT.get(source["basis"], source["basis"])))
        elif re.search(r"-N[CD]\b", source["licence"]):
            left_out.append((source["source_id"], f"{source['licence']} does not allow every use"))
        else:
            taken.append(source)

    with tempfile.TemporaryDirectory(prefix="frankensim-catalog-") as work:
        tarfile.open(fileobj=io.BytesIO(git("archive", commit, "--", SEED))).extractall(work, filter="data")

        def material(verb, *paths):
            done = subprocess.run([program, "material", verb, *map(str, paths)], capture_output=True, text=True, timeout=300)
            return done.returncode, done.stdout, done.stderr

        def compile_one(source):
            name = source["source_id"]
            folder, card = Path(work) / SEED / name, Path(work) / f"{name}.fsmcdpk"
            text, licence = (folder / "manifest.tsv").read_text(encoding="utf-8"), source["licence"]
            cited = "; ".join(row[1] for row in rows(text) if row[0] == "citation")
            if source["basis"] == FACTS:
                licence, terms = NO_LICENCE, TERMS.findall(text)
                if len(terms) != 1:
                    return name, None, "its manifest does not state its terms once"
                if NO_LICENCE not in terms[0]:
                    text = TERMS.sub(lambda line: f"{line[1]}; {NO_LICENCE}", text)
                    (folder / "manifest.tsv").write_text(text, encoding="utf-8")
            code, says, error = material("check", folder)
            holds = {found.replace("_", "-") for found in re.findall(r"^property=(.*)$", says, re.M)}
            if "\nfamily=properties\n" in says and NAMED & holds:
                with open(folder / "manifest.tsv", "a", encoding="utf-8") as file:
                    file.write(f"material\t{name}\t{phase(name)}\t{name}\n")
            if code == 0:
                code, says, error = material("compile", folder, card)
            if code or not cited:
                return name, None, (error or "no citation").strip().splitlines()[0].replace(work, "").replace("\t", " ")
            shutil.copyfile(card, out / card.name)
            family = re.search(r"^family=(.*)$", says, re.M)[1]
            return name, [name, family, ", ".join(sorted(holds)) or "-", source["basis"], licence, source["link"], cited], None

        with ThreadPoolExecutor(4) as pool:
            done = list(pool.map(compile_one, taken))
    cards = [columns for _, columns, _ in done if columns]
    left_out += [(name, f"does not compile: {why}") for name, _, why in done if why]
    title = f"# frankensim material catalog, {len(cards)} cards, from {commit}\n"
    with open(out / "CATALOG.tsv", "w", encoding="utf-8") as file:
        file.write(title + HOW_TO_USE + "name\tfamily\tproperties\tbasis\tlicence\tlink\tcitation\n")
        file.writelines("\t".join(columns) + "\n" for columns in sorted(cards))
    with open(out / "LEFT_OUT.tsv", "w", encoding="utf-8") as file:
        file.write(f"# bundles of the same commit that are not in this folder, {len(left_out)}\nname\treason\n")
        file.writelines("\t".join(row) + "\n" for row in sorted(left_out))
    size = sum(path.stat().st_size for path in out.glob("*.fsmcdpk"))
    print(title[2:-1])
    print(f"{size} bytes; {len(left_out)} left out, {sum(bool(why) for *_, why in done)} of them because they do not compile")
    for name, _, why in done:
        if why:
            print(f"  {name}: {why}")


if __name__ == "__main__":
    main()
