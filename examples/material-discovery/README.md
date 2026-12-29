# Use a supplier sheet or your own measurement

Copy [supplier-alloy](supplier-alloy/) into an empty working directory.
The numbers describe a fictional alloy for this example. Only the two TSV
files are needed to make a card. Keep the tabs. The JSON file asks for
conductivity at 300 K. With `frankensim` on your path, run

```sh
frankensim material check supplier-alloy
mkdir materials
frankensim material compile supplier-alloy materials/acme.fsmcdpk
frankensim material check acme-alloy-7
frankensim discover supplier-alloy/at-300-k.json acme-alloy-7
frankensim new heatsink mine.txt
```

Replace the material and air lines in `mine.txt` and add the insulation line.
These example inputs fix the cooling conditions so the solver can skip
the extra runs it uses to test assumptions.

```text
material    acme-alloy-7
air         20 C, fan 2 L/s, 42.3 Pa, leak 1.6 cm2
insulated   bottom, sides, ends
```

Run `frankensim run mine.txt`. The program finds the card in `materials/`.
To compare the two conductors, repeat in a second empty directory with
the conductivity in `properties.tsv` changed from 167 to 40. The same
heat load gives a hotter peak with the poorer conductor.

The program looks in `materials` beside the executable and then in
`./materials`. The query above should find 167 W/(m K). Replace the name
with a directory to search its packs together. A file
path takes precedence. If a name matches several cards, use the full state
or hash shown by `material check`. A project can use `--materials acme-alloy-7`
when it names this same card. Its binding still has to match.

## Take a card from the catalog of a release

A release archive has a folder `catalog` with about 500 cards whose sources allow
copies. `catalog/CATALOG.tsv` lists the properties, licence and citation of each.
Look at a card, then write its whole name in a short file:

```sh
./frankensim material check catalog/inconel-x750-nasa-cr-71699.fsmcdpk
```

```text
material    inconel-x750-nasa-cr-71699
```

For a part of the name the program lists the cards that have it and takes none:
`nickel` is in the names of several steels. If you use a card often, copy it into
`materials`; there `inconel x750` is enough. Copy only the cards you need. A name
that fits two cards in `materials` is refused, and some cards of the catalog are
second sources for a built-in material.

Many cards hold at one temperature only, or their source states none; a run then
says what is missing. `catalog/LEFT_OUT.tsv` names the bundles of this repository
that are not in the folder, with the reason.

## Search for a property or choose a material

`complete` means the pack covers the requested properties and conditions.
For example, [copper-dc-conductor.json](copper-dc-conductor.json) asks for
electrical resistivity from 283.15 to 303.15 K. Its filename does not limit
the search to copper. Both the aluminum and copper conductor packs qualify.
If you have installed the annealed copper pack, select it by name from this
directory with `frankensim discover copper-dc-conductor.json copper-annealed-iacs-nbs-hb100`.

In an electrothermal scene a pack name can replace a path to a material or
interface.

## Compare a kitchen using an installed food card

For the native commands, copy the [frozen fries folder](../../data/matdb/kitchen-v1/foods/potato-fry-shoestring-frozen/),
[fryer request](../../crates/fs-cli/tests/kitchen_wasm_parity/commissary_fried_3200.request.json)
and [changes](../../crates/fs-cli/tests/kitchen_wasm_parity/commissary_fried_3200.changes.json)
into a fresh directory. Keep their names.

```sh
mkdir materials
frankensim material compile potato-fry-shoestring-frozen materials/fries.fsmodpk
frankensim kitchen-run commissary_fried_3200.request.json day
frankensim kitchen-whatif commissary_fried_3200.request.json commissary_fried_3200.changes.json comparison
```

The loads name `potato-fry-shoestring-frozen`. Look for that name in
`bill.food_pack_hashes` in `day/kitchen_run.json` and in the base and option
reports under `comparison/`. The hash identifies the food used in each run.
The browser uses its built-in food cards.

## Read the supplier example

In [manifest.tsv](supplier-alloy/manifest.tsv), name the material, phase and
condition. Give a citation you can find again, such as a sheet revision or
your measurement date and notebook page. Keep `private` for your own use.
In [properties.tsv](supplier-alloy/properties.tsv) the observation row
identifies the sample and method. The next three rows give its conductivity
in W/(m K), an absolute uncertainty of 5 W/(m K) without a stated confidence
level, and the allowed temperature range from 230 to 400 K. Use your source's
limits. Give one value per condition.

Checking a folder writes nothing. Compiling needs a new filename. Check a
saved pack by path to see its source, conditions and hash. If a name fits
several cards, use a listed path or a full state such as
`"acme-alloy-7/solid/as supplied rev 0"`.
