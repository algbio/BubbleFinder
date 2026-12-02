# BubbleFinder

[![CI](https://github.com/algbio/BubbleFinder/actions/workflows/bruteforce.yml/badge.svg)](https://github.com/algbio/BubbleFinder/actions/workflows/bruteforce.yml)
[![Bioconda](https://img.shields.io/conda/vn/bioconda/bubblefinder)](https://anaconda.org/bioconda/bubblefinder)
[![GitHub release](https://img.shields.io/github/v/release/algbio/BubbleFinder.svg?style=flat-square)](https://github.com/algbio/BubbleFinder/releases/latest)
[![GPLv3 License](https://img.shields.io/badge/License-GPL%20v3-yellow.svg)](https://opensource.org/licenses/)
[![Open Source](https://badges.frapsoft.com/os/v1/open-source.svg?v=103)](https://opensource.org/)

**BubbleFinder** identifies potential sites of genetic variation in pangenome graphs. In these graphs, nodes represent DNA sequences and links connect them. For example, the paths in region (a) share the same flanking sequences, `u` and `v`, and differ only at one base: A or G.

<p align="center">
  <img src="docs/bubble-examples.svg" width="1000" alt="A single pangenome graph with an ultrabubble/snarl that is an isobubble (a), a snarl containing a loop that is an allobubble (b), and a d-bubble with an extra link (c). Colored dots show the haplotypes that go through each boundary node.">
</p>

Arrow-shaped nodes show sequence orientation. A path can follow links in either direction, but must leave each node through the opposite end from which it entered.

The colored dots are haplotypes, the paths given in the input (P or W lines of a GFA, or the haplotypes of a GBZ). A dot above a node means that this haplotype goes through it. The blue and orange haplotypes go through the whole graph. The green one starts inside (b), so it goes through `w` and `x` but not `v`. In (a), `u` and `v` have the same haplotypes, so (a) is an **isobubble**. In (b), `v` and `w` have different haplotypes, so (b) is an **allobubble**. See [Haplobubbles](#haplobubbles).

For genome and pangenome graphs in GFA or GBZ format, BubbleFinder can:

- Find **superbubbles** ([Onodera et al., 2013](#ref-onodera2013)), **snarls** and **ultrabubbles** ([Paten et al., 2017](#ref-paten2017)) efficiently using algorithms we developed.
- Find **d-bubbles**, a type of variation site we defined using dominator trees ([Sena et al., forthcoming](#ref-dominator-bubbles)).
- Classify bubbles by the haplotypes that traverse them: **isobubbles** and **allobubbles**, together called **haplobubbles**. See [Haplobubbles](#haplobubbles).
- Export ultrabubble nesting hierarchies and SPQR-tree decompositions.
- Save the SPQR trees of a graph in a `.spqri` index, so later runs skip that work. See [Index files](#index-files).

### Choosing a bubble type

| Command | Regions to look for |
|---|---|
| `ultrabubbles` | Regions without loops or branches ending inside them (a). |
| `snarls` | Regions that also allow loops or branches ending inside them (b). |
| `d-bubbles` | Regions that allow links between internal nodes and nodes outside their boundaries (c). See [details](docs/d-bubbles.md). |
| `superbubbles` | Regions with one entrance, one exit and no internal loops in a directed sequence graph. |
| `haplobubbles` | Bubbles of any of the types above whose two ends are traversed by haplotypes, classified as isobubbles or allobubbles. See [Haplobubbles](#haplobubbles). |
| `isobubbles` | Bubbles whose two ends are traversed by exactly the same haplotypes. |
| `allobubbles` | Bubbles whose two ends are both traversed, but by different haplotypes. |

See [Quickstart](#quickstart) for installation and an example.

The commands `snarls`, `superbubbles` and `ultrabubbles --spqr-weak-superbubbles` use a unified SPQR-tree framework ([Sena et al., 2026](#ref-sena2026)) built with our [SPQR-Rust](https://github.com/algbio/spqr-rust) library. SPQR trees split the pangenome graph into smaller parts, making bubbles easier to find ([Di Battista and Tamassia, 1990](#ref-dibattista1990)).

BubbleFinder has been tested on real and synthetic graphs (see [Validation](../../wiki/Validation), [Sena et al., 2026](#ref-sena2026) and [Harviainen et al., 2026](#ref-harviainen2026)). The papers also provide correctness proofs for the algorithms.

---

## Table of Contents

- [Quickstart](#quickstart)
- [Algorithms](#algorithms)
- [Commands overview](#commands-overview)
- [Running BubbleFinder](#running-bubblefinder)
  - [Input data](#input-data)
  - [Index files](#index-files)
  - [Command-line options](#command-line-options)
- [Output format](#output-format)
- [References](#references)

**Additional resources (Wiki):**
- [Flowchart](../../wiki/Flowchart), which details execution paths for all commands
- [Internals](../../wiki/Internals), covering graph representation, optimization notes, and theoretical background
- [Validation](../../wiki/Validation), describing bruteforce testing and the random test harness

---

## Quickstart

### Prebuilt Linux binary

Download the latest release:

https://github.com/algbio/BubbleFinder/releases/latest

```bash
./BubbleFinder --version
./BubbleFinder --help
./BubbleFinder snarls -g example/tiny1.gfa -o tiny1.snarls
```

### Conda / Bioconda

```bash
conda create -n bubblefinder_env -c conda-forge -c bioconda bubblefinder
conda activate bubblefinder_env
./BubbleFinder --help
```

### Build from source (Linux)

```bash
git clone --recurse-submodules https://github.com/algbio/BubbleFinder && \
cd BubbleFinder && \
cmake -S . -B build && \
cmake --build build -j <NUM_THREADS> && \
mv build/BubbleFinder .
```

Replace `<NUM_THREADS>` with the number of parallel build jobs (e.g. `-j 8`). Omitting `-j` builds single-threaded.

**Dependencies** are handled automatically by the build system:
- SPQR-Rust is built automatically with Cargo. A Rust toolchain must be installed.
- [zstd](https://github.com/facebook/zstd) is detected on the system. If not found, it is fetched and built from source.
- [OpenSSL](https://www.openssl.org/) (`libcrypto`) must be available on the system.
- OpenMP is optional. When found, it enables intra-block parallelism.
- GBZ support pulls in four submodules, all under `external/gbz/` and built automatically:
  - [gbwtgraph](https://github.com/jltsiren/gbwtgraph) is the GBZ/GBWTGraph library
  - [gbwt](https://github.com/jltsiren/gbwt) is the GBWT index
  - [sdsl-lite](https://github.com/vgteam/sdsl-lite) provides low-level data structures
  - [libhandlegraph](https://github.com/vgteam/libhandlegraph) is the handle graph interface

### First analysis

```bash
./BubbleFinder ultrabubbles -g graph.gfa -o ultrabubbles.txt
```

The result lists the boundary node IDs of each region. See [Output format](#output-format) for details.

---

## Algorithms

### Unified SPQR-tree framework

The theoretical linear-time bounds (`O(|V|+|E|)`) for this framework are described in [Sena et al., 2026](#ref-sena2026).

> [!IMPORTANT]
> `snarls` computes **all** snarls and aims to replicate the behavior of [`vg snarls -a -T`](https://github.com/vgteam/vg), **but** `vg` outputs only a pruned, linear-size *snarl decomposition*.\
> Therefore, `BubbleFinder` may output **more** snarls than `vg snarls`.

### Ultrabubble methods

The default method worked on all pangenome graphs we tested. We did not observe any of the [special cases](#ultrabubble-special-cases) described below. The default method and `--d-bubbles` are generally the fastest options.

| Option | Method |
|---|---|
| No method flag (default) | Uses graph orientation. |
| `--doubled` | Uses a doubled graph and more RAM. |
| `--spqr-weak-superbubbles` | Uses the [SPQR method](#unified-spqr-tree-framework). |
| `--d-bubbles` | Finds ultrabubbles using dominator trees. See [which regions are searched](docs/d-bubbles.md). |

The method flags cannot (of course) be combined.

Output options:

- `-T` / `--include-trivial`: include trivial ultrabubbles.
- `--clsd-trees <file>`: export the nesting hierarchy, in default or `--doubled` mode only.
- `--compact-output-chains`: compact compatible endpoint pairs into chains. See [Output format](#output-format).

`--d-bubbles` cannot be combined with `--clsd-trees` or `--compact-output-chains`. See [Command-line options](#command-line-options) for shared flags such as `-g`, `-o` and `-j`.

> [!NOTE]
> The default orientation-based method runs in `O(|V|+|E|)` time. Its correctness proof and benchmarks are described in [Harviainen et al., 2026](#ref-harviainen2026).

<a id="ultrabubble-special-cases"></a>
<details>
<summary>Special cases</summary>

For GFA/GBZ files, the default method needs each connected part of the graph to have an end (a **tip**, often a chromosome end) or a point whose removal separates the graph into several parts (a **cut vertex**).

For parts with neither, prefer the [SPQR method](#ref-sena2026). The current `--spqr-weak-superbubbles` option does not yet support this case.

</details>

### D-bubbles via dominator trees

This method needs at least two ends (**tips**) of the graph.

D-bubbles use reciprocal immediate dominators in the augmented doubled graph. The implementation uses the Lengauer--Tarjan algorithm with `O((|V|+|E|) log(|V|+|E|))` worst-case time. See [the definition and coverage](docs/d-bubbles.md).

> [!NOTE]
> The definition, proofs, and benchmarks are described in [Sena et al., preprint forthcoming](#ref-dominator-bubbles).

### Haplobubbles

A **haplobubble** is a bubble whose two ends are both traversed by haplotypes. The haplotypes at the two ends tell two kinds apart:

- an **isobubble**: exactly the same haplotypes pass through both ends;
- an **allobubble**: both ends are traversed, but not by the same haplotypes (for example, one starts, ends or breaks inside the region).

For an end `x`, `H(x)` is the set of haplotypes that visit `x` at least once. A bubble with ends `a` and `b` is an isobubble when `H(a) = H(b)` (non-empty). It is an allobubble when both sets are non-empty and differ. If one set is empty, it is not a haplobubble: only `all` reports it, as `unknown`.

Haplobubbles are looked for among all snarls, superbubbles, ultrabubbles and 2-separations. One table covers every bubble type.

| Command | Rows written |
|---|---|
| `haplobubbles` | isobubbles and allobubbles, in one table |
| `isobubbles` | isobubbles only |
| `allobubbles` | allobubbles only |
| `all` | every bubble, including those with an `unknown` haplotype class |

Haplotypes come from the **P-lines and W-lines** of a GFA file, or from the haplotypes stored in a GBZ file. A GFA without paths gives no haplobubble: every bubble is `unknown`.

Options: `--endpoint-haplotypes`, `--minimality`, `--expand-pairs` (see [Command-line options](#command-line-options)). The output is described in [Output format](#output-format).

---

## Commands overview

| Command | Typical input | Output endpoints | Notes |
|---|---|---|---|
| `snarls` | bidirected GFA / GBZ | oriented incidences (`a+`, `d-`) | uses compressed SPQR path and may output cliques |
| `superbubbles` | bidirected GFA / GBZ (default) or directed (`--directed`) | segment IDs (`a`, `e`) in bidirected mode, oriented IDs (`a+`, `e-`) in directed mode | see [superbubble input convention](#directed-mode-for-superbubbles) |
| `ultrabubbles` | bidirected GFA / GBZ | oriented incidences | four methods. See [Ultrabubble methods](#ultrabubble-methods) |
| `spqr-tree` | GFA / GBZ only | `.spqr` v0.4 | connected components + BC-tree + SPQR decomposition |
| `d-bubbles` | bidirected GFA / GBZ | oriented incidences | d-bubbles |
| `haplobubbles`, `isobubbles`, `allobubbles`, `all` | GFA with P/W lines, or GBZ | oriented incidences, in a tab-separated table | see [Haplobubbles](#haplobubbles) |
| `spqri-create` | GFA / GBZ | `.spqri` index | see [Index files](#index-files) |

The bubble commands exclude trivial bubbles by default. Use `-T` to include them.

For a detailed walkthrough of all execution paths, see the [Flowchart](../../wiki/Flowchart) on the Wiki.

---

## Running BubbleFinder

```text
./BubbleFinder <command> -g <graphFile> -o <outputFile> [options]
```

Available commands:
- `superbubbles` find superbubbles (bidirected by default, use `--directed` for directed mode)
- `snarls` find snarls (bidirected GFA or GBZ, compressed SPQR path)
- `ultrabubbles` find ultrabubbles (see [Ultrabubble methods](#ultrabubble-methods) for all methods and output options)
- `spqr-tree` output the connected components, BC-tree and SPQR decomposition in `.spqr` v0.4 format
- `d-bubbles` find d-bubbles (see [docs/d-bubbles.md](docs/d-bubbles.md))
- `haplobubbles`, `isobubbles`, `allobubbles`, `all` find bubbles and classify them by haplotypes (see [Haplobubbles](#haplobubbles))
- `spqri-create` build a `.spqri` index that the commands above can read instead of the graph (see [Index files](#index-files))

### Input data

| Extension | Format | Description |
|---|---|---|
| `.gfa` / `.gfa1` | GFA1 | Graphical Fragment Assembly format |
| `.gbz` | GBZ | vg/gbwtgraph binary format. Topology-only loading is used by default |
| `.graph` | BubbleFinder text | Simple directed edge list (see below) |
| `.spqri` | BubbleFinder index | Built from a graph by `spqri-create` (see [Index files](#index-files)) |

BubbleFinder `.graph` text format:
- first line: two integers `n` (number of node IDs) and `m` (number of directed edges)
- next `m` lines: `u v` (one directed edge per line)
- `u` and `v` are arbitrary node identifiers (strings without whitespace)

Force the input format with `--gfa`, `--gfa-directed`, or `--graph`. Input files can be compressed (gzip, bzip2, xz), auto-detected from the file suffix.

> [!NOTE]
> `spqr-tree` currently requires **GFA or GBZ input**.

#### Directed mode for superbubbles

Each segment has two states, `a+` and `a-`, representing its two sequence orientations. In bidirected mode, a GFA link `L a + b - 0M` gives `a+ → b-` and its reverse-complement arc `b+ → a-`.

With automatic format detection, `superbubbles --directed` follows only the direction written in each GFA link record. To read the GFA as bidirected while reporting oriented endpoints, use `superbubbles --directed --gfa`.

### Index files

A `.spqri` index stores the SPQR trees of a graph and, by default, its haplotypes. Build it once with `spqri-create`; later runs then read it with `-g` instead of the graph and skip that work.

```text
./BubbleFinder spqri-create -g graph.gfa -o graph.spqri
./BubbleFinder snarls       -g graph.spqri -o snarls.txt
./BubbleFinder haplobubbles -g graph.spqri -o haplobubbles.tsv
```

`snarls`, `superbubbles`, `haplobubbles`, `isobubbles`, `allobubbles` and `all` read an index and write the same output as from the graph. `ultrabubbles`, `d-bubbles` and `spqr-tree` need the graph itself.

With `--no-spqr-haplotypes`, the index leaves the haplotypes out. It is smaller, but the haplobubble commands then find no haplobubble in it.

### Command-line options

| Option | Description |
|---|---|
| `-g <file>` | Input graph file (possibly compressed) |
| `-o <file>` | Output file |
| `-j <threads>` | Number of threads |
| `--gfa` | Force GFA input (bidirected) |
| `--gfa-directed` | Force GFA input interpreted as directed graph |
| `--graph` | Force `.graph` text format |
| `--directed` | Use directed mode for `superbubbles`. See [input convention](#directed-mode-for-superbubbles) |
| `--doubled` | Use doubled-graph algorithm for `ultrabubbles` (higher RAM use) |
| `--d-bubbles` | Find ultrabubbles by filtering d-bubbles (for `ultrabubbles`) |
| `--spqr-weak-superbubbles` | Use the SPQR method to find ultrabubbles |
| `--sp-compress <mode>` | SPQR compression mode: `on` (default), `off`, or `macro-direct` |
| `-T`, `--include-trivial` | Include trivial bubbles in output |
| `--endpoint-haplotypes` | Write the haplotypes passing through each end (haplobubble commands, see [Output format](#output-format)) |
| `--minimality <on\|off>` | Keep only minimal bubbles (`on`, default) or every bubble (`off`) (haplobubble commands) |
| `--expand-pairs` | Write one `pair` row per bubble instead of grouped rows, which can be much larger (haplobubble commands) |
| `--no-spqr-haplotypes` | Leave the haplotypes out of the index (`spqri-create`, see [Index files](#index-files)) |
| `--compact-output-chains` | Compact compatible endpoint pairs into chains (see [Output format](#output-format)) |
| `--clsd-trees <file>` | Write ultrabubble hierarchy to `<file>` (`ultrabubbles` only) |
| `-m <bytes>` | Stack size in bytes |
| `-h`, `--help` | Show help and exit |

---

## Output format

`snarls`, `superbubbles`, `ultrabubbles` and `d-bubbles` write plain text to the file given by `-o <outputFile>`. The first line is a single integer `N` (the number of result lines that follow), and lines 2 through N+1 each contain one result. `haplobubbles`, `isobubbles`, `allobubbles` and `all` write a tab-separated table instead (see Haplobubbles and All below). `spqr-tree` uses the format described below.

Each result line encodes one or more **bubbles**, identified by their endpoints. What an "endpoint" looks like depends on the command: `snarls`, `ultrabubbles`, and `d-bubbles` use **oriented incidences** (e.g. `a+`, `d-`), `superbubbles` in bidirected mode uses **segment IDs without orientation** (e.g. `a`, `e`), and `superbubbles --directed` uses **oriented IDs** (e.g. `a+`, `e-`).

For snarls and ultrabubbles, `--compact-output-chains` compacts compatible output pairs by joining opposite incidences of the same node: for example, `a+ b-` and `b+ c-` become `a+ c-`. Each resulting line contains only the chain's two outer endpoints. Snarl clique rows are not compacted. This option cannot be used with `ultrabubbles --d-bubbles`.

For `superbubbles` in the default bidirected mode, output endpoints have no orientation signs, so `--compact-output-chains` currently leaves the output unchanged.

<details>
<summary><strong>Snarls</strong></summary>

By default, **trivial snarls** are excluded. Use `-T` / `--include-trivial` to include them.

**With `-T`**: each line contains at least two incidences. A line with `k ≥ 2` incidences encodes **all bubbles defined by two of these incidences** (clique representation).

Example on `example/tiny1.gfa`:

```bash
./BubbleFinder snarls -T -g example/tiny1.gfa -o example/tiny1.snarls --gfa
```

```text
2
g+ k-
a+ d- f+ g-
```

- `g+ k-` → single bubble `{g+, k-}`.
- `a+ d- f+ g-` → all bubbles: `{a+, d-}`, `{a+, f+}`, `{a+, g-}`, `{d-, f+}`, `{d-, g-}`, `{f+, g-}`.

**Without `-T`** (default): trivial pairs are excluded without expanding the cliques. A clique that contains a trivial pair is written as several smaller cliques, so a line can still contain more than two oriented incidences. The lines can overlap; together they cover exactly the non-trivial snarls.

</details>

<details>
<summary><strong>Superbubbles</strong></summary>

In **bidirected mode** (default), each result line contains exactly two segment IDs (no orientation):

```text
3
a b
e f
b e
```

These bubbles are obtained after running the superbubble algorithm on the doubled directed graph and applying the orientation projection (see [Internals](../../wiki/Internals) on the Wiki).

In **directed mode** (`--directed`), each result line contains two oriented IDs:

```text
3
a+ b-
e+ f-
b+ e-
```

</details>

<details>
<summary><strong>Ultrabubbles</strong></summary>

A list of bubbles, each represented by two oriented incidences (`segmentID+` / `segmentID-`):

```text
N
a+ d-
g+ k-
...
```

Oriented mode (default), doubled mode (`--doubled`) and dominator mode (`--d-bubbles`) produce the same output format.

To compute ultrabubbles by filtering d-bubbles:

```bash
./BubbleFinder ultrabubbles --d-bubbles -g graph.gfa -o ultrabubbles.txt -j 8
```

Use `-T` to include trivial ultrabubbles. This mode searches regions between ends of the graph and warns when some regions are not covered.

With the default or `--doubled` method, use `--clsd-trees <file>` to also output the **hierarchical nesting structure**. Each line in that file is a rooted tree in parenthesized form:

- leaf bubble: `<X,Y>`
- internal bubble: `(child1,...,childk)<X,Y>`

where `X` and `Y` are oriented incidences such as `a+` or `d-`.

</details>

<details>
<summary><strong>D-bubbles</strong></summary>

The first line gives the number of d-bubbles. Each following line contains one bubble as two signed node IDs, separated by a space:

```text
2
a+ d-
g- k+
```

The signs identify the sides of the endpoints used by the bubble. For `a+ d-`, a traversal leaves `a` through `+` and enters `d` through `-`. In the reverse direction, it leaves `d` through `-` and enters `a` through `+`.

Each bubble is listed once, using the original node IDs. The rows contain only its two endpoints.

By default, bubbles must contain at least one node besides their two endpoints. Use `-T` to also include bubbles with no internal node:

```bash
./BubbleFinder d-bubbles -g graph.gfa -o d-bubbles.txt -T
```

</details>

<details>
<summary><strong>Haplobubbles</strong></summary>

The output is a tab-separated table: a header line, then six columns.

| Column | Meaning |
|---|---|
| `factor_type` | How the row lists its bubbles: `pair`, `bipartite`, `clique` (see below) |
| `left_signed` | One end, or a comma-separated list of ends |
| `right_signed` | The other end, or a list of ends (empty for `clique`) |
| `topology_class` | The bubble types of the pair, comma-separated: `snarl`, `superbubble`, `ultrabubble`, `2sep` |
| `haplotype_class` | `isobubble`, `allobubble`, or `unknown` (only with `all`) |
| `represented_pairs` | The number of bubbles (pairs of ends) the row stands for |

**Ends.** An end is a segment with a side, as in the `snarls` output. `a+` or `a-` is the side of `a` that faces into the bubble. The two sides of one segment are never paired.

**Bubble types.** `snarl`, `superbubble` and `ultrabubble` have their usual meaning. `2sep` marks two ends that cut the graph into separate parts (a 2-separation); such a pair is not always a snarl. A row lists every type that holds for the same pair with the same sides, e.g. `snarl,2sep,ultrabubble`. Superbubbles have a direction, from source to sink, so each is written twice: `a+ -> b-` and its reverse complement `b- -> a+`. The second row carries only `superbubble`.

**Grouped rows.** When many ends pair with each other, one row can stand for several bubbles. This keeps the output small:

| `factor_type` | Bubbles represented |
|---|---|
| `pair` | the single pair `left_signed`–`right_signed` |
| `bipartite` | every end of `left_signed` with every end of `right_signed` |
| `clique` | every two different ends of `left_signed` (`right_signed` is empty) |

For one bubble per row, use `--expand-pairs`.

**Example.** Three haplotypes go through two SNP-like bubbles in a row, `u -> x|y -> v` and `v -> p|q -> w`. `hap3` stops at `v`:

```text
S	u	A
S	x	C
S	y	G
S	v	T
S	p	A
S	q	C
S	w	G
L	u	+	x	+	0M
L	u	+	y	+	0M
L	x	+	v	+	0M
L	y	+	v	+	0M
L	v	+	p	+	0M
L	v	+	q	+	0M
L	p	+	w	+	0M
L	q	+	w	+	0M
P	hap1	u+,x+,v+,p+,w+	*
P	hap2	u+,y+,v+,q+,w+	*
P	hap3	u+,x+,v+	*
```

`./BubbleFinder haplobubbles -g example.gfa -o example.tsv` writes:

```text
factor_type	left_signed	right_signed	topology_class	haplotype_class	represented_pairs
pair	p+	q+	snarl,2sep	allobubble	1
pair	p-	q-	snarl,2sep	allobubble	1
pair	u+	v-	snarl,2sep,superbubble,ultrabubble	isobubble	1
pair	v-	u+	superbubble	isobubble	1
pair	v+	w-	snarl,2sep,superbubble,ultrabubble	allobubble	1
pair	w-	v+	superbubble	allobubble	1
pair	x+	y+	snarl,2sep	allobubble	1
pair	x-	y-	snarl,2sep	allobubble	1
```

- `u+ v-` is the first bubble. All three haplotypes pass through `u` and `v`, so it is an **isobubble**. It is a snarl, an ultrabubble, a 2-separation and a superbubble from `u` to `v`. The next row is the same superbubble, read the other way.
- `v+ w-` is the second one. `hap3` passes through `v` but not `w`: an **allobubble**.
- `x+ y+`, `x- y-`, `p+ q+` and `p- q-` are the snarls formed by the two alleles of each bubble.
- Minimality is on by default. With `--minimality off`, the 2-separations that are only chains of smaller bubbles are written too (four more `bipartite` and `clique` rows on this graph).

`isobubbles` would write only the two `isobubble` rows, and `allobubbles` the six others. `all` writes the same table, plus `unknown` rows (see All below).

Rows come in no particular order.

**Haplotypes at each end.** `--endpoint-haplotypes` writes a second file next to the table, `X.endpoint_haplotypes.tsv` for `-o X.tsv`. It lists the haplotypes that pass through each end. For the example above:

```text
#haplotypes	3
#haplotype	0	hap1
#haplotype	1	hap2
#haplotype	2	hap3
segment	haplotypes
p	0
q	1
u	all
v	all
w	0-1
x	0,2
y	1
```

- The first line gives the number of haplotypes `N`. Then come one line per haplotype, with its number (0 to N-1) and its name, and the header `segment	haplotypes`.
- Each segment used as an end appears once. Its haplotypes are ranges of numbers (`0-41,43-89`, `3,17,52`), `all` if every haplotype passes through it, `-` if none does.
- A haplotype is a P-line, or all W-lines of one sample and haplotype number (named `sample#haplotype`); in a GBZ file, one sample and phase (named `sample#phase`).
- Comparing the sets of two ends gives back the `haplotype_class` column.
- With no haplotypes in the graph, the file holds only the line `#haplotypes	0` and the header.

</details>

<details>
<summary><strong>All</strong></summary>

`all` writes the same tab-separated table as Haplobubbles: a header line, then six columns. It keeps every bubble, so `haplotype_class` can also be `unknown`: at least one end of the bubble is visited by no haplotype.

| Column | Meaning |
|---|---|
| `factor_type` | How the row lists its bubbles: `pair`, `bipartite`, `clique` |
| `left_signed` | One end, or a comma-separated list of ends |
| `right_signed` | The other end, or a list of ends (empty for `clique`) |
| `topology_class` | The bubble types of the pair, comma-separated: `snarl`, `superbubble`, `ultrabubble`, `2sep` |
| `haplotype_class` | `isobubble`, `allobubble`, or `unknown` |
| `represented_pairs` | The number of bubbles (pairs of ends) the row stands for |

Ends, bubble types and grouped rows work as in Haplobubbles above. `--expand-pairs` writes one bubble per row.

**Example.** Add a third bubble `w -> r|s -> t` to the graph of the Haplobubbles example. No haplotype goes past `w`:

```text
S	r	A
S	s	C
S	t	G
L	w	+	r	+	0M
L	w	+	s	+	0M
L	r	+	t	+	0M
L	s	+	t	+	0M
```

`./BubbleFinder all -g example.gfa -o example.tsv` writes the eight rows of the Haplobubbles example, plus four `unknown` rows:

```text
factor_type	left_signed	right_signed	topology_class	haplotype_class	represented_pairs
pair	r+	s+	snarl,2sep	unknown	1
pair	r-	s-	snarl,2sep	unknown	1
pair	t-	w+	snarl,2sep,superbubble,ultrabubble	unknown	1
pair	w+	t-	superbubble	unknown	1
```

- `w+ t-` is the new bubble. `hap1` and `hap2` pass through `w`, but no haplotype passes through `t`.
- `r+ s+` and `r- s-` are the snarls formed by its two alleles. No haplotype passes through `r` or `s`.

`haplobubbles` on the same graph writes only the eight rows of the first example. With `--endpoint-haplotypes`, `r`, `s` and `t` get `-`.

</details>

<details>
<summary><strong>SPQR-tree</strong></summary>

The `spqr-tree` command writes a `.spqr` file according to the [SPQR tree file format](https://github.com/sebschmi/SPQR-tree-file-format) specification (version **v0.4**). BubbleFinder writes the header:

```text
H v0.4 https://github.com/sebschmi/SPQR-tree-file-format
```

For details on line types and semantics, refer to the specification repository.

</details>

---

## References

- <a id="ref-dibattista1990"></a> Giuseppe Di Battista, Roberto Tamassia. *On-line graph algorithms with SPQR-trees*. ICALP 1990, LNCS 443:598–611. DOI: [10.1007/BFb0032061](https://doi.org/10.1007/BFb0032061).

- <a id="ref-onodera2013"></a> Taku Onodera, Kunihiko Sadakane, Tetsuo Shibuya. *Detecting Superbubbles in Assembly Graphs*. WABI 2013, LNCS 8126:338–348. DOI: [10.1007/978-3-642-40453-5_26](https://doi.org/10.1007/978-3-642-40453-5_26).

- <a id="ref-paten2017"></a> Benedict Paten, Adam M. Novak, Erik Garrison, Glenn Hickey. *Superbubbles, Ultrabubbles and Cacti*. RECOMB 2017, LNCS 10229:173–189. DOI: [10.1007/978-3-319-56970-3_11](https://doi.org/10.1007/978-3-319-56970-3_11).

- <a id="ref-sena2026"></a> Francisco Sena, Aleksandr Politov, Corentin Moumard, Massimo Cairo, Romeo Rizzi, Manuel Cáceres, Sebastian Schmidt, Juha Harviainen, Alexandru I. Tomescu. *Identifying bubble-like subgraphs in linear-time via a unified SPQR-tree framework*. arXiv:2604.08071 (2026). https://arxiv.org/abs/2604.08071

- <a id="ref-harviainen2026"></a> Juha Harviainen, Francisco Sena, Corentin Moumard, Aleksandr Politov, Sebastian Schmidt, Alexandru I. Tomescu. *Scalable Computation of Ultrabubbles in Pangenomes by Orienting Bidirected Graphs*. Bioinformatics 42(Supplement_1):btag235 (2026). DOI: https://doi.org/10.1093/bioinformatics/btag235

- <a id="ref-dominator-bubbles"></a> Francisco Sena, Corentin Moumard, Juha Harviainen, Luís Russo, Alexandru I. Tomescu. *Dominator-bubbles: variation structures beyond separability in pangenome graphs*. Preprint forthcoming.

- <a id="ref-gartner2019direct"></a> Fabian Gärtner, Peter F. Stadler. *Direct superbubble detection*. Algorithms 12(4):81, 2019. DOI: 10.3390/a12040081. https://www.mdpi.com/1999-4893/12/4/81

- <a id="ref-gbz"></a> Jouni Sirén, Benedict Paten. *GBZ file format for pangenome graphs*. Bioinformatics 38(22):5012–5018, 2022. DOI: 10.1093/bioinformatics/btac656. https://academic.oup.com/bioinformatics/article/38/22/5012/6731924

- <a id="ref-vg"></a> vg toolkit (GitHub): https://github.com/vgteam/vg

- <a id="ref-bubblegun"></a> BubbleGun (GitHub): https://github.com/fawaz-dabbaghieh/bubble_gun
