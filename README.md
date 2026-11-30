# BubbleFinder

[![CI](https://github.com/algbio/BubbleFinder/actions/workflows/bruteforce.yml/badge.svg)](https://github.com/algbio/BubbleFinder/actions/workflows/bruteforce.yml)
[![Bioconda](https://img.shields.io/conda/vn/bioconda/bubblefinder)](https://anaconda.org/bioconda/bubblefinder)
[![GitHub release](https://img.shields.io/github/v/release/algbio/BubbleFinder.svg?style=flat-square)](https://github.com/algbio/BubbleFinder/releases/latest)
[![GPLv3 License](https://img.shields.io/badge/License-GPL%20v3-yellow.svg)](https://opensource.org/licenses/)
[![Open Source](https://badges.frapsoft.com/os/v1/open-source.svg?v=103)](https://opensource.org/)

`BubbleFinder` computes **all snarls**, **superbubbles**, and **ultrabubbles** in genomic and pangenomic **GFA** and **GBZ** graphs (i.e. bidirected graphs).

All algorithms run in **linear time** in the size of the input graph (`O(|V|+|E|)`). Ultrabubbles are computed using two modes: **oriented mode** (default), which orients the bidirected graph and reduces to directed weak superbubbles, and **doubled mode** (`--doubled`), which builds a doubled directed graph with no connected-component restriction but uses more RAM.

---

## Table of Contents

- [Quickstart](#quickstart)
- [Commands overview](#commands-overview)
- [Running BubbleFinder](#running-bubblefinder)
  - [Input data](#input-data)
  - [Command-line options](#command-line-options)
- [Output format](#output-format)
- [Haplobubbles](#haplobubbles)
- [References](#references)

**Additional resources (Wiki):**
- [Flowchart](../../wiki/Flowchart), which details execution paths for all commands
- [Internals](../../wiki/Internals), covering graph representation, optimization notes, and theoretical background
- [Validation](../../wiki/Validation), describing bruteforce testing and the random test harness

---

### Snarls and superbubbles via SPQR trees

BubbleFinder first builds the undirected version of the input bidirected graph, then uses the [SPQR trees](https://en.wikipedia.org/wiki/SPQR_tree) of its biconnected components to identify all snarls and superbubbles.

> [!IMPORTANT]
> `snarls` computes **all** snarls and aims to replicate the behavior of [`vg snarls -a -T`](https://github.com/vgteam/vg), **but** `vg` outputs only a pruned, linear-size *snarl decomposition*.  
> Therefore, `BubbleFinder` may output **more** snarls than `vg snarls`.

> [!NOTE]
> Empirical performance (snarls & superbubbles). Benchmarks and theory are reported in [Sena, Politov et al., 2025](#ref-sena-politov2025).

### Ultrabubbles via linear-time orientation + reduction to weak superbubbles

Ultrabubbles use a different approach (not SPQR-based). BubbleFinder first orients the bidirected graph into a directed graph using a DFS-based procedure, then runs a linear-time directed weak superbubble algorithm on the result and maps the output back to ultrabubbles in the original bidirected graph.

> [!NOTE]
> The ultrabubble method, correctness proof, and benchmarks are described in [Harviainen et al., 2026](#ref-harviainen2026).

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
- A Rust toolchain with Cargo is required for `spqr-rust`.
- [spqr-rust](https://github.com/algbio/spqr-rust) is the SPQR backend and is built with Cargo.
- [zstd](https://github.com/facebook/zstd) is detected on the system. If not found, it is fetched and built from source.
- [OpenSSL](https://www.openssl.org/) (`libcrypto`) must be available on the system.
- OpenMP is optional; when found, it enables intra-block parallelism.
- GBZ support pulls in four submodules, all under `external/gbz/` and built automatically:
  - [gbwtgraph](https://github.com/jltsiren/gbwtgraph) is the GBZ/GBWTGraph library
  - [gbwt](https://github.com/jltsiren/gbwt) is the GBWT index
  - [sdsl-lite](https://github.com/vgteam/sdsl-lite) provides low-level data structures
  - [libhandlegraph](https://github.com/vgteam/libhandlegraph) is the handle graph interface

---

## Commands overview

| Command | Typical input | Output endpoints | Notes |
|---|---|---|---|
| `snarls` | bidirected GFA / GBZ | oriented incidences (`a+`, `d-`) | uses compressed SPQR path; may output cliques |
| `superbubbles` | bidirected GFA / GBZ (default) or directed (`--directed`) | segment IDs (`a`, `e`) in bidirected mode; oriented IDs (`a+`, `e-`) in directed mode | computed on doubled directed graph + orientation projection (bidirected) or directly (directed) |
| `ultrabubbles` | bidirected GFA / GBZ | oriented incidences | oriented mode (default), doubled mode (`--doubled`), or SPQR weak-superbubble backend (`--spqr-weak-superbubbles`) |
| `spqr-tree` | GFA / GBZ only | `.spqr` v0.4 | connected components + BC-tree + SPQR decomposition |

All commands except `spqr-tree` exclude trivial bubbles by default (use `-T` to include them), and are validated against a brute-force implementation on randomly generated graphs (see [Validation](../../wiki/Validation) on the Wiki).

For a detailed walkthrough of all execution paths, see the [Flowchart](../../wiki/Flowchart) on the Wiki.

---

## Running BubbleFinder

```text
./BubbleFinder <command> -g <graphFile> -o <outputFile> [options]
```

Available commands:
- `superbubbles` find superbubbles (bidirected by default, use `--directed` for directed mode)
- `snarls` find snarls (bidirected GFA or GBZ; compressed SPQR path)
- `ultrabubbles` find ultrabubbles (oriented mode by default, use `--doubled` or `--spqr-weak-superbubbles` for alternative backends)
- `spqr-tree` output the connected components, BC-tree and SPQR decomposition in `.spqr` v0.4 format

> [!WARNING]
> In oriented mode (default), `ultrabubbles` requires **at least one tip or one cut vertex per connected component** in the input graph (otherwise it will fail). Use `--doubled` if your graph has tipless and cut-vertex-free connected components.

### Input data

| Extension | Format | Description |
|---|---|---|
| `.gfa` / `.gfa1` | GFA1 | Graphical Fragment Assembly format |
| `.gbz` | GBZ | vg/gbwtgraph binary format; topology-only loading is used by default |
| `.graph` | BubbleFinder text | Simple directed edge list (see below) |

BubbleFinder `.graph` text format:
- first line: two integers `n` (number of node IDs) and `m` (number of directed edges)
- next `m` lines: `u v` (one directed edge per line)
- `u` and `v` are arbitrary node identifiers (strings without whitespace)

Force the input format with `--gfa`, `--gfa-directed`, or `--graph`. Input files can be compressed (gzip, bzip2, xz), auto-detected from the file suffix.

> [!NOTE]
> `spqr-tree` currently requires **GFA or GBZ input**.

### Command-line options

| Option | Description |
|---|---|
| `-g <file>` | Input graph file (possibly compressed) |
| `-o <file>` | Output file |
| `-j <threads>` | Number of threads |
| `--gfa` | Force GFA input (bidirected) |
| `--gfa-directed` | Force GFA input interpreted as directed graph |
| `--graph` | Force `.graph` text format |
| `--directed` | Interpret graph as directed (for `superbubbles`) |
| `--doubled` | Use doubled-graph algorithm (for `ultrabubbles`) |
| `--spqr-weak-superbubbles` | Use the SPQR weak-superbubble backend (for `ultrabubbles`) |
| `--sp-compress <mode>` | Snarls SPQR compression mode: `macro-direct` (default), `on`, `off`, or `instrument` |
| `-T`, `--include-trivial` | Include trivial bubbles in output |
| `--compact-output-chains` | Compact consecutive output bubbles into maximal chains |
| `--clsd-trees <file>` | Write ultrabubble hierarchy to `<file>` (`ultrabubbles` only) |
| `-m <bytes>` | Stack size in bytes |
| `-h`, `--help` | Show help and exit |

---

## Output format

All commands write plain text to the file given by `-o <outputFile>`. The first line is a single integer `N` (the number of result lines that follow), and lines 2 through N+1 each contain one result.

Each result line encodes one or more **unordered pairs of endpoints**. What an "endpoint" looks like depends on the command: `snarls` and `ultrabubbles` use **oriented incidences** (e.g. `a+`, `d-`), `superbubbles` in bidirected mode uses **segment IDs without orientation** (e.g. `a`, `e`), and `superbubbles --directed` uses **oriented IDs** (e.g. `a+`, `e-`).

With `--compact-output-chains`, consecutive output pairs are merged into maximal chains; each line contains the two external endpoints of one chain.

<details>
<summary><strong>Snarls</strong></summary>

By default, **trivial snarls** are excluded. Use `-T` / `--include-trivial` to include them.

**With `-T`**: each line contains at least two incidences. A line with `k ≥ 2` incidences encodes **all unordered pairs** among them (clique representation).

Example on `example/tiny1.gfa`:

```bash
./BubbleFinder snarls -T -g example/tiny1.gfa -o example/tiny1.snarls --gfa
```

```text
2
g+ k-
a+ d- f+ g-
```

- `g+ k-` → single pair `{g+, k-}`.
- `a+ d- f+ g-` → all pairs: `{a+, d-}`, `{a+, f+}`, `{a+, g-}`, `{d-, f+}`, `{d-, g-}`, `{f+, g-}`.

**Without `-T`** (default): cliques are expanded, trivial pairs filtered, each line contains exactly two oriented incidences.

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

These pairs are obtained after running the superbubble algorithm on the doubled directed graph and applying the orientation projection (see [Internals](../../wiki/Internals) on the Wiki).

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

A flat list of endpoint pairs where each endpoint is an oriented incidence (`segmentID+` / `segmentID-`):

```text
N
a+ d-
g+ k-
...
```

Both oriented mode (default) and doubled mode (`--doubled`) produce the same output format.

To also output the **hierarchical nesting structure**, use `--clsd-trees <file>`. Each line in that file is a rooted tree in parenthesized form:

- leaf bubble: `<X,Y>`
- internal bubble: `(child1,...,childk)<X,Y>`

where `X` and `Y` are oriented incidences such as `a+` or `d-`.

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

## Haplobubbles

A **haplobubble** is a bubble whose two ends are both traversed by haplotypes of the graph. Comparing the haplotypes at the two ends separates two kinds:

- an **isobubble**: exactly the same haplotypes pass through both ends;
- an **allobubble**: both ends are traversed, but not by the same set of haplotypes (for example, a haplotype that starts, ends or breaks inside the region).

For an end `x`, its haplotype set `H(x)` contains every haplotype that visits `x` at least once. A bubble with ends `a` and `b` is an isobubble when `H(a) = H(b)` (non-empty), and an allobubble when both sets are non-empty and differ. When one of the two sets is empty, the bubble is not a haplobubble; it is reported as `unknown` by `all` only.

Haplobubbles are found among all snarls, superbubbles, ultrabubbles and 2-separations of the graph, so one table covers every bubble type.

### Running

```text
./BubbleFinder haplobubbles -g graph.gfa -o haplobubbles.tsv
./BubbleFinder isobubbles   -g graph.gfa -o isobubbles.tsv
./BubbleFinder allobubbles  -g graph.gfa -o allobubbles.tsv
```

| Command | Rows written |
|---|---|
| `haplobubbles` | isobubbles and allobubbles, in one table |
| `isobubbles` | isobubbles only |
| `allobubbles` | allobubbles only |
| `all` | every bubble, including those with an `unknown` haplotype class |

The haplotypes are read from the **P-lines and W-lines** of a GFA file, or from the haplotypes stored in a GBZ file. A GFA without paths gives no haplobubble (every bubble is `unknown`).

Options specific to these commands:

| Option | Description |
|---|---|
| `--endpoint-haplotypes` | Also write the haplotypes passing through each end (see [below](#haplotypes-at-each-end)) |
| `--minimality <on\|off>` | `on` (default): drop a bubble that is only a chain of two smaller consecutive bubbles. `off`: keep every bubble |
| `-T`, `--include-trivial` | Include trivial bubbles |
| `--expand-pairs` | Write one `pair` row per bubble instead of grouped rows (can be much larger) |

### Reading the output

The output is a tab-separated table with a header line and six columns:

| Column | Meaning |
|---|---|
| `factor_type` | How the row lists its bubbles: `pair`, `bipartite`, `clique` (see below) |
| `left_signed` | One end, or a comma-separated list of ends |
| `right_signed` | The other end, or a list of ends (empty for `clique`) |
| `topology_class` | The bubble types of the pair, comma-separated: `snarl`, `superbubble`, `ultrabubble`, `2sep` |
| `haplotype_class` | `isobubble`, `allobubble`, or `unknown` (only with `all`) |
| `represented_pairs` | The number of bubbles (pairs of ends) the row stands for |

**Ends.** An end is a segment with a side, as in the `snarls` output: `a+` or `a-` is the side of segment `a` that faces into the bubble. The two sides of the same segment are never paired with each other.

**Bubble types.** `snarl`, `superbubble` and `ultrabubble` are the usual definitions. `2sep` marks two ends that cut the graph into separate parts (a 2-separation); such a pair is not always a snarl. One row lists every type that holds for the same pair with the same sides, e.g. `snarl,2sep,ultrabubble`. A superbubble has a direction, from its source to its sink: it is written twice, once in each direction (`a+ -> b-` and its reverse complement `b- -> a+`), and the second row carries only `superbubble`.

**Grouped rows.** To keep the output small when many ends pair with each other, one row can stand for several bubbles:

| `factor_type` | Bubbles represented |
|---|---|
| `pair` | the single pair `left_signed`–`right_signed` |
| `exception` | a single pair, like `pair` |
| `bipartite` | every end of `left_signed` with every end of `right_signed` |
| `clique` | every two different ends of `left_signed` (`right_signed` is empty) |
| `bipartite_except`, `clique_except` | like `bipartite` / `clique`, but only some of these combinations are bubbles of this row; `represented_pairs` gives their number |

To get every bubble on its own row, use `--expand-pairs`.

**Example.** In this graph, three haplotypes go through two consecutive SNP-like bubbles, `u -> x|y -> v` and `v -> p|q -> w`. `hap3` stops at `v`:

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

- `u+ v-` is the first bubble. All three haplotypes pass through `u` and through `v`: it is an **isobubble**. It is a snarl, an ultrabubble, a 2-separation and a superbubble from `u` to `v`; the next row is the same superbubble read in the opposite direction.
- `v+ w-` is the second bubble. `hap3` passes through `v` but not through `w`: it is an **allobubble**.
- The rows `x+ y+`, `x- y-`, `p+ q+` and `p- q-` are the snarls formed by the two alleles of each bubble.
- Minimality is on by default. `--minimality off` also writes the 2-separations that are only chains of smaller bubbles (four more `bipartite` and `clique` rows on this graph).

`isobubbles` would write only the two `isobubble` rows, `allobubbles` the six others. `all` writes the same table plus, on graphs where some ends are visited by no haplotype, the `unknown` rows.

The order of the rows is not significant.

### Haplotypes at each end

With `--endpoint-haplotypes`, a second file is written next to the table: for `-o X.tsv`, it is `X.endpoint_haplotypes.tsv`. It lists the haplotypes that pass through each end of the table. For the example above:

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

- The first line gives the number of haplotypes `N`, followed by one line per haplotype with its number (0 to N-1) and its name, then the header `segment	haplotypes`.
- Each segment used as an end in the table appears once. Its haplotypes are written as ranges of numbers (`0-41,43-89`, `3,17,52`), `all` when every haplotype passes through it, and `-` when none does.
- A haplotype is a P-line, or all W-lines of one sample and haplotype number (named `sample#haplotype`); in a GBZ file, one sample and phase (named `sample#phase`).
- Comparing the sets of two ends gives back the `haplotype_class` column.
- When the graph has no haplotypes, the file contains only the line `#haplotypes	0` and the header.

### Changes to the outputs

- `haplobubbles`, `isobubbles`, `allobubbles` and `all` are new commands. They write the tab-separated table described above, with a header line, instead of the plain-text output of the other commands (an integer `N` followed by `N` lines).
- `snarls` without `-T` no longer expands its cliques into pairs: a line can still list more than two incidences, and the lines together cover exactly the non-trivial snarls. See [Snarls](#output-format).

---

## References

- <a id="ref-sena-politov2025"></a> Francisco Sena, Aleksandr Politov, Corentin Moumard, Manuel Cáceres, Sebastian Schmidt, Juha Harviainen, Alexandru I. Tomescu. *Identifying all snarls and superbubbles in linear-time, via a unified SPQR-tree framework*. arXiv:2511.21919 (2025). https://arxiv.org/abs/2511.21919

- <a id="ref-harviainen2026"></a> Juha Harviainen, Francisco Sena, Corentin Moumard, Aleksandr Politov, Sebastian Schmidt, Alexandru I. Tomescu. *Scalable Computation of Ultrabubbles in Pangenomes by Orienting Bidirected Graphs*. bioRxiv 2026.03.28.714704 (2026). DOI: https://doi.org/10.64898/2026.03.28.714704

- <a id="ref-gartner2019direct"></a> Fabian Gärtner, Peter F. Stadler. *Direct superbubble detection*. Algorithms 12(4):81, 2019. DOI: 10.3390/a12040081. https://www.mdpi.com/1999-4893/12/4/81

- <a id="ref-gbz"></a> Jouni Sirén, Benedict Paten. *GBZ file format for pangenome graphs*. Bioinformatics 38(22):5012–5018, 2022. DOI: 10.1093/bioinformatics/btac656. https://academic.oup.com/bioinformatics/article/38/22/5012/6731924

- <a id="ref-vg"></a> vg toolkit (GitHub): https://github.com/vgteam/vg

- <a id="ref-bubblegun"></a> BubbleGun (GitHub): https://github.com/fawaz-dabbaghieh/bubble_gun
