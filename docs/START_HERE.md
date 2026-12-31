# Start here

FrankenSim solves the physics problem in a file and says how far to trust the answer. The download is complete: it
needs no compiler, no account and no network.

## 1. Download it

**The first release is not published yet, so these links lead nowhere today.** Until it is, build the program from the
[source repository](https://github.com/Dicklesworthstone/frankensim) and go on with step 2.

On a Mac with an Apple chip, in a terminal:

```sh
curl -LO https://github.com/Dicklesworthstone/frankensim/releases/download/v0.0.1/frankensim-0.0.1-aarch64-apple-darwin.tar.gz
curl -LO https://github.com/Dicklesworthstone/frankensim/releases/download/v0.0.1/frankensim-0.0.1-aarch64-apple-darwin.tar.gz.sha256
shasum -a 256 -c frankensim-0.0.1-aarch64-apple-darwin.tar.gz.sha256
tar -xzf frankensim-0.0.1-aarch64-apple-darwin.tar.gz
cd frankensim-0.0.1-aarch64-apple-darwin
export PATH="$PWD:$PATH"
frankensim --version
```

The third command must print `OK`. The `export` line lets this terminal find the program under its plain name. In a new
terminal, go to the folder and type that line again.

On Linux with an Intel or AMD processor, write `x86_64-unknown-linux-musl` in place of `aarch64-apple-darwin`, and
`sha256sum -c` in place of `shasum -a 256 -c`. On Windows, open an Ubuntu terminal of the Windows Subsystem for Linux
(`wsl --install` sets it up) and do the same as on Linux.

If you download with a browser instead, macOS may refuse to open the programs. This removes the mark that the browser
put on them: `xattr -d com.apple.quarantine frankensim fs-checker`.

## 2. Get an answer

```sh
frankensim new heatsink my-heatsink.txt
frankensim run my-heatsink.txt
```

The first command writes a dozen lines about an aluminium heatsink with a fan. The second one solves it. That can take
minutes, and longer with more fins; the program says so, and then prints nothing until it has an answer. After that it solves
the heatsink a few more times to find out what its own assumptions are worth. The last lines are:

```text
answer
  the hottest point is 32.7 C, and it has to stay below 75.0 C: yes, 42.3 C are left and the known errors add up to 3.0 C
  the figures behind it: frankensim explain 1338532b71514de039812404e60af84dc8e02e6367e48a09550125d752275894
```

Above them stands everything that the file did not say and the program had to assume: where each assumption comes from,
what it is worth in degrees, and the words that change it.

An answer can also be `no`, or `not decided`. `Not decided` means that the errors could still turn the answer around: either
the known ones are larger than the distance to the limit, or nobody measured one of them. The line says which it is, and how
large an unmeasured error would have to be to turn the answer around. If the program had to assume the size of an unmeasured
error, the line also says what the answer would be with that size.

The program can also refuse a question, for example when no law it knows covers the case. Then there is no answer, but a line
that begins with `ERROR` and says why, and one that begins with `FIX` and says what to change.

The folder `my-heatsink-full` holds the complete description that was solved. It can say things the short file has no words
for. Once you change it, run it instead of the short file: `frankensim run my-heatsink-full/my-heatsink.fsim`. The program
never writes over a file there that you changed.

## 3. Change something

Open `my-heatsink.txt` in any editor, change `3 W` to `12 W`, save it, and run it again:

```sh
frankensim run my-heatsink.txt
```

Now the hottest point is at 70.9 C. That is 4.1 C under the limit, but the known errors add up to 12.1 C, so the answer is
`not decided`.

The program knows fifty-four materials by name; the comments in `frankensim new slab my-slab.txt` list them. For any other, look
its thermal conductivity up and write it down, with how far off it may be:

```text
  material    cast aluminum, 96 W/(m K), 15 %
```

Or look in the folder `catalog`. It holds about eight hundred cards with numbers from published sources, and
`catalog/CATALOG.tsv` lists what each one has, where the numbers come from and under what licence. For about a quarter of
them no licence is known: those numbers were taken as facts, with their citation. Write the whole name of a card:

```text
  material    inconel-x750-nasa-cr-71699
```

If you write only `inconel`, the program lists the cards that have the word in their name.

Many cards have their number for one temperature only, and a run needs it from the room up to your limit. The program then
does not take the name alone. It prints the line to write instead, with the number of the card, and you say how far off that
may be:

```text
  material    aluminum-6063-t6-mil-hdbk-694a, 200.5 W/(m K), 10 %
```

If you know what the material has to do and not what it is called, ask for it by its values:

```sh
frankensim material find thermal-conductivity above "100 W/m/K" density below "3000 kg/m^3"
```

Each answer names the temperature and the conditions its number was published for, and says when a part may still miss the
limit.

You can look at a part from a CAD program before anything is solved: how large it is, whether it is closed, what it weighs,
where it balances and how thin its thinnest wall is:

```sh
frankensim part my-part.step --material "aluminum 6061-T6"
```

Add where it is held, and you get the frequencies at which it rings, so that you can keep a motor or a fan away from
them:

```sh
frankensim part my-part.step --material "aluminum 6061-T6" --hold z=min --frequencies 5
```

`z=min` is the face it stands on. `x=12` takes the flat faces at that place, `"x=0, x=80"` holds both ends, and
`--hold nothing` lets it hang free. The held faces do not move at all here; a real clamp gives a little, so the real part
rings somewhat lower.

[Three real bars](../examples/measured-bars/README.md) show how close such a number comes to a measurement.

Say what pushes on it, and you get how far it bends, where the stress is largest, and at how many times this load the
material yields:

```sh
frankensim part my-part.step --material "aluminum 6061-T6" --hold x=min --load "200 N along -z on x=max"
```

The force is spread over the flat faces at that place. `weight along -z` is the weight of the part itself, and
`;` stands between several loads that act together. A sharp inner edge has no largest stress, and the answer says when
that is the case: give such an edge the radius it has in the real part.

`aluminum 6063-T6` (most extruded profiles), `aluminum 5052-H32` (sheet metal), `aluminum A380` (die castings), `aluminum A356-T6` and `aluminum 356-T6` (castings),
`aluminum 7050-T7451`, `aluminum 7075-T6`, `stainless 304`, `stainless 316`, `stainless 17-4PH`, `mild steel` (with the
least yield strength that A 36 asks for), `steel 1025`, `steel 4130`, `titanium Ti-6Al-4V`, `Inconel 718` and
`polycarbonate` come with the program too. `aluminum 5052` without its temper gets the strength of the softest one. `steel 1020`,
`steel 4140`, `gray cast iron`, `copper` and `brass C36000` have no yield strength: that depends on the grade and on how the
metal was worked and heat-treated.
`printed PLA` is one print of 90 % infill, pulled along its layers until it broke. Across them a print is weaker, and no
number says by how much.

For the weight alone more names will do: plastics (`ABS`, `PLA`, `PETG`, `PTFE`, `acetal`, `acrylic`, `nylon 6`,
`rigid PVC`, `polypropylene`, `high density polyethylene`), pure metals and woods. Where a handbook prints a range, the
answer gives the range of the weight. `--material x` lists every name. `acrylic`, `rigid PVC`, `polypropylene` and
`high density polyethylene` also bend and ring once you add their Poisson ratio, which their source does not give:
`--poisson 0.37`.

A STEP file may hold a whole assembly. The answer then names its parts, and `--only` looks at one of them:

```sh
frankensim part examples/parts/adafruit-1782-mcp9808.step --only "MSOP8_0.65MM" --density "1850 kg/m^3"
```

If a face or an edge of a file cannot be read, the answer names it by its number there. Parts without such a face can still
be taken out of the assembly. An STL file works too. It does not say its unit, so you have to: add `--unit mm`. The same
file can take the place of the sizes in a heatsink file: write `shape my-part.step` instead of `base` and `fins`.

So far the answer is the temperature of the metal. For a chip under it, say where the chip sits and what is in between, by
thickness and conductivity or by the resistance on a data sheet (`0.4 K/W`), with how far off that may be. The limit then
holds for the chip:

```text
  heat        12 W on 20 x 20 mm
  joint       75 um, 1.3 W/(m K), 30 %
```

Without a place the chip sits in the middle of the bottom. Say where its middle is, counted from the left front corner of
the base, and write a line for each when there are several. The answer is then the hottest metal, so leave `joint` out:

```text
  heat        10 W on 12 x 12 mm at 20 x 30 mm
  heat        5 W on 8 x 8 mm at 60 x 30 mm
```

Without a fan, write `still`. The part then stands upright, with its fins running up and down, and its own heat moves the
air:

```text
  air         20 C, still
```

In still air a part can lose as much heat by radiation as to the air. Say what its surface is, or give the emissivity and how
far off that may be:

```text
  surface     black anodized
```

The fins see each other, so all cooled faces together radiate less than a flat piece of that surface would; the answer lists
both numbers. Without the line nothing radiates. Radiation only helps, so a `yes` stands without it; where it could turn a `no`
around, the answer is `not decided` and says by how much.

Fins that stand close together warm each other's air and lose less heat than one plate does. No law measured for every such
part exists, so the program takes two published ones and what lies between them, with 20 % more at both ends. The number shown
is for the middle. A `yes` holds where the part cools worst, a `no` where it cools best, and in between the answer is
`not decided`.

If you know the heat transfer coefficient, from a data sheet or a measurement, state it and how far off it may be:

```text
  air         20 C, 25 W/m2K, 10 %
```

Without the last number the answer is `not decided`, because nobody said how good the coefficient is.

Every run is kept in the file `frankensim.db` in the same folder, under the long name that the answer prints. With two such
names:

```sh
frankensim compare <first run> <second run>
```

`compare` ends with what changed, and whether that is more than the known errors of both runs. For two kitchens it lists
every figure that differs, and ends with the two bills.

## 4. Look behind the answer

```sh
frankensim explain <run>
frankensim report <run>
```

`explain` ends with the result and with what each known error may be worth. `report` writes a page for the browser and the
same page as data. For a heatsink, the temperatures of the whole part are there too, as a `.vtu` file for ParaView.

## 5. Give a result to somebody else

```sh
frankensim package <run>
fs-checker <run>.fspkg --expected-root <root>
```

The first command writes one file and prints its `merkle_root`. Send the file, and give the root by another way, for example
on the phone. Whoever receives both needs only `fs-checker` to see that the file is the one you sent, unchanged. Without the
root, `fs-checker` finds damage, but not a file that somebody changed and gave a new root. Neither check proves that the
physics is right: the package says which errors were measured and which were not.

## 6. Go on

| You have | Type |
| --- | --- |
| a wall or an insulating board | `frankensim new slab my-slab.txt` |
| a bracket, cut from a square plate, that must not bend too far | `frankensim new bracket my-bracket.txt` |
| a restaurant kitchen and its energy bill | `frankensim new kitchen my-kitchen.txt` |
| curiosity | `frankensim run examples/assemblies/drum_strike.fsim` |
| a car's wheel on a bump | `frankensim run examples/system/quarter_car.json` |

Do you have a deck for Abaqus, CalculiX or Nastran already, from FreeCAD or PrePoMax for example? It runs as it is:

```sh
frankensim run examples/static-deck/cantilever.inp
```

The answer gives the displacements, stresses and support forces on the deck's own elements. Decks for steady temperatures,
for both together and for natural frequencies work the same way. A card that the program cannot follow is refused by its
name, and a card without effect on the answer is listed.

Each `new` file is run like the first one. `frankensim help` shows the main commands, and `frankensim help all` shows every
command with an example. The examples work in this folder.

The answers are estimates. Do not build something on which people depend without a measurement or a second calculation.
