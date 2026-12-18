#!/usr/bin/env bash
# Regression tests for two BubbleFinder issues seen on ecoli50.gfa:
#   1. superbubbles without -T must not report trivial superbubbles
#   2. ultrabubbles must report the node sides that face the bubble, the same convention as snarls, d-bubbles and haplobubbles: "a+ d-" = leave a through +, enter d through -. All ultrabubble methods must give the same signed pairs.
#
# Pairs are compared as unordered pairs of node sides. "1+ 4-" and "4- 1+" are equal; "1- 4+" (both signs flipped) is a DIFFERENT pair.
#
# Usage: tests/bubble_output/run.sh /path/to/BubbleFinder
set -u
BF=${1:?usage: run.sh /path/to/BubbleFinder}
HERE=$(cd "$(dirname "$0")" && pwd)
G=$HERE/graphs
WORK=$(mktemp -d "${TMPDIR:-/tmp}/bf-regression.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
pass=0; fail=0; failed=()

# Sort the two tokens of each result line, then sort the lines; skip the count line
normalize() { tail -n +2 "$1" | awk 'NF==2 { if ($2 < $1) print $2" "$1; else print $1" "$2 }' | LC_ALL=C sort; }

check() {  # name expected-pairs-separated-by-commas command...
    local name=$1 expected=$2; shift 2
    local out=$WORK/out.txt
    rm -f "$out"
    if ! "$@" -o "$out" >"$WORK/log" 2>&1; then
        echo "FAIL $name (exit code; see log below)"; sed 's/^/     /' "$WORK/log" | tail -3
        fail=$((fail+1)); failed+=("$name"); return
    fi
    local got want
    got=$(normalize "$out" | paste -sd, -)
    want=$(printf '%s\n' "$expected" | tr ',' '\n' | awk 'NF==2 { if ($2 < $1) print $2" "$1; else print $1" "$2 }' | LC_ALL=C sort | paste -sd, -)
    if [ "$got" = "$want" ]; then
        echo "ok   $name"; pass=$((pass+1))
    else
        echo "FAIL $name"; echo "     expected: $want"; echo "     got:      $got"
        fail=$((fail+1)); failed+=("$name")
    fi
}

echo "== Issue 1: trivial superbubbles are excluded unless -T"
# 1-2-3, SNP 3-{4|5}-6, 6-7: <1,2> <2,3> <6,7> are trivial, <3,6> is not
check sb_chain_default        "3 6"                     "$BF" superbubbles -g "$G/s1_chain_snp.gfa"
check sb_chain_T              "1 2,2 3,3 6,6 7"         "$BF" superbubbles -T -g "$G/s1_chain_snp.gfa"
check sb_chain_directed       "3+ 6+"                   "$BF" superbubbles --directed -g "$G/s1_chain_snp.gfa"
check sb_chain_directed_T     "1+ 2+,2+ 3+,3+ 6+,6+ 7+" "$BF" superbubbles --directed -T -g "$G/s1_chain_snp.gfa"
# Same graph with links written as +-, -+ and -- (nodes 2 and 7 reverse-complemented)
check sb_mixed_signs_default  "3 6"                     "$BF" superbubbles -g "$G/s2_chain_mixed_signs.gfa"
check sb_mixed_signs_T        "1 2,2 3,3 6,6 7"         "$BF" superbubbles -T -g "$G/s2_chain_mixed_signs.gfa"
# Indel 1->2->3 plus 1->3: the ends are linked directly but node 2 is inside, so it is NOT trivial
check sb_indel_default        "1 3"                     "$BF" superbubbles -g "$G/s3_indel.gfa"
check sb_indel_directed       "1+ 3+"                   "$BF" superbubbles --directed -g "$G/s3_indel.gfa"

echo "== Issue 2: ultrabubble orientation (all methods must agree)"
# u -> x|y -> v -> p|q -> w with u..w = 1..7
for method in default --d-bubbles --spqr-weak-superbubbles --doubled; do
    m=(); [ "$method" = default ] || m=("$method")
    check "ub_forward[$method]"         "1+ 4-,4+ 7-" "$BF" ultrabubbles "${m[@]}" -g "$G/u1_forward.gfa"
    # node ids decrease along the path (u=7 ... w=1)
    check "ub_reverse_ids[$method]"     "7+ 4-,4+ 1-" "$BF" ultrabubbles "${m[@]}" -g "$G/u2_reverse_ids.gfa"
    # middle node v stored reverse-complemented
    check "ub_reversed_middle[$method]" "1+ 4+,4- 7-" "$BF" ultrabubbles "${m[@]}" -g "$G/u3_reversed_middle.gfa"
    # same graph as u1, every link written in its -- form
    check "ub_minus_links[$method]"     "1+ 4-,4+ 7-" "$BF" ultrabubbles "${m[@]}" -g "$G/u4_minus_minus_links.gfa"
done
check ub_compact_chains           "1+ 7-"       "$BF" ultrabubbles --compact-output-chains -g "$G/u1_forward.gfa"

# --clsd-trees must name the same sides as the main output of the same run (the doubled graph holds each bubble twice, as x -> y and its mirror)
check_trees() {  # name extra-options...
    local name=$1; shift
    if ! "$BF" ultrabubbles "$@" -g "$G/u3_reversed_middle.gfa" -o "$WORK/ub.txt" \
            --clsd-trees "$WORK/trees.txt" >"$WORK/log" 2>&1; then
        echo "FAIL $name (exit code)"; sed 's/^/     /' "$WORK/log" | tail -3
        fail=$((fail+1)); failed+=("$name"); return
    fi
    local t o
    t=$(grep -o '<[^>]*>' "$WORK/trees.txt" | tr -d '<>' | tr ',' ' ' | awk '{ if ($2 < $1) print $2" "$1; else print $1" "$2 }' | LC_ALL=C sort -u | paste -sd, -)
    o=$(normalize "$WORK/ub.txt" | LC_ALL=C sort -u | paste -sd, -)
    if [ -n "$t" ] && [ "$t" = "$o" ]; then echo "ok   $name"; pass=$((pass+1));
    else echo "FAIL $name"; echo "     trees:  $t"; echo "     output: $o"; fail=$((fail+1)); failed+=("$name"); fi
}
check_trees ub_clsd_trees_match_output

# Random graph 115 of the bruteforce harness: in the doubled graph 5- -> ... -> 5+ leaves node 5 and comes back to the same side. --doubled used to report "5- 5-"
for t in "" -T; do
    name="ub_loop_back_doubled_matches_default${t:+[$t]}"
    if "$BF" ultrabubbles $t -g "$G/u5_loop_back.gfa" -o "$WORK/a.txt" >"$WORK/log" 2>&1 &&
       "$BF" ultrabubbles --doubled $t -g "$G/u5_loop_back.gfa" -o "$WORK/b.txt" >>"$WORK/log" 2>&1; then
        a=$(normalize "$WORK/a.txt" | paste -sd, -); b=$(normalize "$WORK/b.txt" | paste -sd, -)
        self=$(tail -n +2 "$WORK/b.txt" | awk '$1 == $2' | paste -sd, -)
        if [ "$a" = "$b" ] && [ -z "$self" ]; then echo "ok   $name"; pass=$((pass+1));
        else echo "FAIL $name"; echo "     default:   $a"; echo "     --doubled: $b"; fail=$((fail+1)); failed+=("$name"); fi
    else
        echo "FAIL $name (exit code)"; sed 's/^/     /' "$WORK/log" | tail -3; fail=$((fail+1)); failed+=("$name")
    fi
done
check_trees "ub_clsd_trees_match_output[--doubled]" --doubled

echo
echo "passed: $pass  failed: $fail"
[ $fail -eq 0 ] || { printf '  %s\n' "${failed[@]}"; exit 1; }
