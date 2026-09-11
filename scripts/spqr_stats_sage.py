#!/usr/bin/env python3
"""SageMath runner for BubbleFinder's common SPQR block stream."""

import os
import resource
import struct
import sys
import threading
import time
from array import array

from sage.all import Graph
from sage.graphs.connectivity import TriconnectivitySPQR

BLOCK_MAGIC = b"BFSPQRB\0"
RESULT_MAGIC = b"BFSPQRS\0"
BLOCK_HEADER = struct.Struct("<8sIQ")
BLOCK = struct.Struct("<QQ")
EDGE = struct.Struct("<QQ")
RESULT_HEADER = struct.Struct("<8sIQQQQ")
RESULT_BLOCK = struct.Struct("<QQQQQQQ")
U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")
CHUNK_EDGES = 1 << 16
RSS_SAMPLE_SECONDS = 0.002


def write_u32(stream, value):
    stream.write(U32.pack(value))


def write_u64(stream, value):
    stream.write(U64.pack(value))


def write_string(stream, value):
    data = str(value).encode("utf-8")
    write_u64(stream, len(data))
    stream.write(data)


def write_semantic_divergence(stream, reason):
    write_u32(stream, 2)
    write_string(stream, reason)


def write_structural_block(stream, block_id, original_edges, tree):
    vertices = list(tree.vertex_iterator())
    node_ids = {vertex: index for index, vertex in enumerate(vertices)}
    virtual = {}
    records = []

    for node_id, vertex in enumerate(vertices):
        kind, skeleton = vertex
        if kind not in ("S", "P", "R"):
            raise RuntimeError(f"unsupported SageMath SPQR node kind {kind}")
        skeleton_vertices = [int(value) for value in skeleton.vertex_iterator()]
        skeleton_edges = []
        for first, second, label in skeleton.edge_iterator(labels=True):
            if isinstance(label, str) and label.startswith("newVEdge"):
                edge_index = len(skeleton_edges)
                virtual.setdefault(label, []).append((node_id, edge_index))
                skeleton_edges.append(
                    (int(first), int(second), "virtual", label)
                )
            else:
                try:
                    real_edge = int(label)
                except (TypeError, ValueError) as error:
                    raise RuntimeError(
                        "SageMath skeleton edge lacks an exact real/virtual label"
                    ) from error
                skeleton_edges.append(
                    (int(first), int(second), "real", real_edge)
                )
        records.append((kind, skeleton_vertices, skeleton_edges))

    for label, incidences in virtual.items():
        if len(incidences) != 2:
            raise RuntimeError(
                f"SageMath virtual edge {label} has {len(incidences)} incidences"
            )
    if sum(len(value) for value in virtual.values()) != 2 * tree.num_edges():
        raise RuntimeError(
            "SageMath virtual incidences do not match the SPQR tree edges"
        )

    twins = {}
    for incidences in virtual.values():
        first, second = incidences
        twins[first] = second
        twins[second] = first

    write_u32(stream, 1)
    write_string(stream, block_id)
    write_u64(stream, len(original_edges))
    for edge_id, first, second in original_edges:
        write_u64(stream, edge_id)
        write_string(stream, first)
        write_string(stream, second)
    write_u64(stream, len(records))
    kind_id = {"S": 0, "P": 1, "R": 2}
    for node_id, (kind, skeleton_vertices, skeleton_edges) in enumerate(records):
        write_u64(stream, node_id)
        write_u32(stream, kind_id[kind])
        write_u64(stream, len(skeleton_vertices))
        for vertex in skeleton_vertices:
            write_string(stream, vertex)
        write_u64(stream, len(skeleton_edges))
        for edge_index, (first, second, edge_kind, payload) in enumerate(
            skeleton_edges
        ):
            write_string(stream, first)
            write_string(stream, second)
            if edge_kind == "real":
                write_u32(stream, 0)
                write_u64(stream, payload)
            else:
                if (node_id, edge_index) not in twins:
                    raise RuntimeError(
                        "SageMath virtual edge has no reciprocal twin"
                    )
                twin_node, twin_edge = twins[(node_id, edge_index)]
                write_u32(stream, 1)
                write_u64(stream, twin_node)
                write_u64(stream, twin_edge)


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise RuntimeError("truncated SPQR stats block stream")
    return data


def skip_exact(stream, size):
    while size:
        data = stream.read(min(size, 1 << 20))
        if not data:
            raise RuntimeError("truncated SPQR stats block stream")
        size -= len(data)


def process_peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def current_rss_bytes():
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/statm", "r", encoding="ascii") as stream:
                resident = int(stream.read().split()[1])
            return resident * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            return 0
    return process_peak_rss_bytes()


class DecompositionMeter:
    def __init__(self):
        self.condition = threading.Condition()
        self.active = False
        self.sampling = 0
        self.stop = threading.Event()
        self.baseline = 0
        self.process_peak_before = 0
        self.active_peak = 0
        self.elapsed_ns = 0
        self.peak_rss = 0
        self.peak_delta = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.wait(RSS_SAMPLE_SECONDS):
            with self.condition:
                if not self.active:
                    continue
                self.sampling += 1
            value = current_rss_bytes()
            with self.condition:
                self.active_peak = max(self.active_peak, value)
                self.sampling -= 1
                self.condition.notify_all()

    def begin(self):
        baseline = current_rss_bytes()
        process_peak = process_peak_rss_bytes()
        with self.condition:
            self.baseline = baseline
            self.process_peak_before = process_peak
            self.active_peak = baseline
            self.active = True

    def end(self, elapsed_ns):
        with self.condition:
            self.active = False
            while self.sampling:
                self.condition.wait()
        value = current_rss_bytes()
        with self.condition:
            self.active_peak = max(self.active_peak, value)
            phase_peak = self.active_peak
        process_delta = max(0, process_peak_rss_bytes() - self.process_peak_before)
        self.elapsed_ns += elapsed_ns
        self.peak_rss = max(self.peak_rss, phase_peak)
        self.peak_delta = max(
            self.peak_delta, max(0, phase_peak - self.baseline), process_delta
        )

    def close(self):
        if self.thread is None:
            return
        with self.condition:
            self.active = False
        self.stop.set()
        self.thread.join()
        self.thread = None


def prepare_only(input_path, result_path):
    # Separate BFSPQRP v1 contract. No solver/decomposition meter is constructed.
    prepared = skipped = conversion_ns = 0
    with open(input_path, "rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        magic, version, blocks = BLOCK_HEADER.unpack(read_exact(stream, BLOCK_HEADER.size))
        if magic != BLOCK_MAGIC or version != 1:
            raise RuntimeError("unsupported SPQR stats block stream")
        if blocks > (size - stream.tell()) // BLOCK.size:
            raise RuntimeError("truncated SPQR stats block headers")
        for block_id in range(blocks):
            n, e = BLOCK.unpack(read_exact(stream, BLOCK.size))
            if e > (size - stream.tell()) // EDGE.size:
                raise RuntimeError("truncated SPQR stats block edges")
            eligible = n >= 3 or (n == 2 and e >= 3)
            sources, targets = array("Q"), array("Q")
            remaining = e
            while remaining:
                count = min(remaining, CHUNK_EDGES)
                data = read_exact(stream, count * EDGE.size)
                for u, v in EDGE.iter_unpack(data):
                    if u >= n or v >= n or u == v:
                        raise RuntimeError("invalid edge in SPQR stats block stream")
                    if eligible:
                        sources.append(u)
                        targets.append(v)
                remaining -= count
                del data
            if not eligible:
                skipped += 1
                continue
            started = time.perf_counter_ns()
            graph = Graph(multiedges=True, loops=False)
            graph.add_vertices(range(n))
            graph.add_edges((sources[i], targets[i], i) for i in range(e))
            elapsed = time.perf_counter_ns() - started
            if elapsed < 0:
                raise RuntimeError("preparation clock moved backwards")
            if graph.num_verts() != n or graph.num_edges() != e:
                raise RuntimeError("SageMath preparation graph counts differ from input")
            conversion_ns += elapsed
            prepared += 1
            del graph, sources, targets
        if stream.read(1):
            raise RuntimeError("trailing data in SPQR stats block stream")
    with open(result_path, "w", encoding="ascii") as output:
        output.write(f"BFSPQRP 1 sagemath {blocks} {prepared} {skipped} 0 0 {conversion_ns} 0\n")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--prepare-only":
        prepare_only(sys.argv[2], sys.argv[3])
        return
    measure_conversion = len(sys.argv) == 4 and sys.argv[3] == "--measure-conversion"
    if len(sys.argv) != 3 and not measure_conversion:
        raise RuntimeError("usage: BubbleFinder-spqr-sage <blocks.bin> <result.bin>")

    meter = DecompositionMeter()
    try:
        with open(sys.argv[1], "rb") as stream, open(sys.argv[2], "w+b") as output:
            magic, version, block_count = BLOCK_HEADER.unpack(
                read_exact(stream, BLOCK_HEADER.size)
            )
            if magic != BLOCK_MAGIC or version != 1:
                raise RuntimeError("unsupported SPQR stats block stream")
            header = struct.Struct("<8sIQQQQQ") if measure_conversion else RESULT_HEADER
            version = 4 if measure_conversion else 3
            output.write(header.pack(RESULT_MAGIC, version, 0, 0, 0, 0,
                                     *([0] if measure_conversion else [])))

            result_count = 0
            conversion_ns = 0
            for block_id in range(block_count):
                node_count, edge_count = BLOCK.unpack(read_exact(stream, BLOCK.size))
                if not (node_count >= 3 or (node_count == 2 and edge_count >= 3)):
                    skip_exact(stream, edge_count * EDGE.size)
                    continue

                # Only the explicit conversion-measuring mode buffers u64
                # columns. Default solve-only keeps its existing chunked path.
                if measure_conversion:
                    sources, targets = array("Q"), array("Q")
                else:
                    graph = Graph(multiedges=True, loops=False)
                    graph.add_vertices(range(node_count))
                remaining = edge_count
                original_edges = []
                while remaining:
                    count = min(remaining, CHUNK_EDGES)
                    data = read_exact(stream, count * EDGE.size)
                    edges = list(EDGE.iter_unpack(data))
                    if any(u >= node_count or v >= node_count or u == v for u, v in edges):
                        raise RuntimeError("invalid edge in SPQR stats block stream")
                    first_edge = edge_count - remaining
                    if measure_conversion:
                        sources.extend(u for u, v in edges)
                        targets.extend(v for u, v in edges)
                    else:
                        labeled = [
                            (u, v, first_edge + offset)
                            for offset, (u, v) in enumerate(edges)
                        ]
                        graph.add_edges(labeled)
                        original_edges.extend(
                            (first_edge + offset, u, v)
                            for offset, (u, v) in enumerate(edges)
                        )
                        del labeled
                    remaining -= count
                    del data, edges
                if measure_conversion:
                    graph_started = time.perf_counter_ns()
                    graph = Graph(multiedges=True, loops=False)
                    graph.add_vertices(range(node_count))
                    graph.add_edges((sources[i], targets[i], i) for i in range(edge_count))
                    elapsed = time.perf_counter_ns() - graph_started
                    if elapsed < 0:
                        raise RuntimeError("SageMath conversion clock moved backwards")
                    conversion_ns += elapsed
                    if conversion_ns > (1 << 64) - 1:
                        raise OverflowError("SageMath conversion time overflow")
                    # Certificate provenance is not backend graph conversion.
                    original_edges = [(i, sources[i], targets[i]) for i in range(edge_count)]
                    del sources, targets

                meter.begin()
                started = time.perf_counter_ns()
                tree = TriconnectivitySPQR(graph, check=False).get_spqr_tree()
                meter.end(time.perf_counter_ns() - started)

                local_s = local_p = local_r = q_count = 0
                for vertex in tree:
                    kind = vertex[0]
                    if kind == "S":
                        local_s += 1
                    elif kind == "P":
                        local_p += 1
                    elif kind == "R":
                        local_r += 1
                    elif kind == "Q":
                        q_count += 1
                    else:
                        raise RuntimeError("SageMath returned an unknown SPQR node type")
                local_nodes = local_s + local_p + local_r
                local_edges = tree.num_edges()
                if q_count or not local_nodes or local_edges + 1 != local_nodes:
                    raise RuntimeError("SageMath returned a non-comparable SPQR tree")
                output.write(
                    RESULT_BLOCK.pack(
                        block_id,
                        node_count,
                        edge_count,
                        local_s,
                        local_p,
                        local_r,
                        local_edges,
                    )
                )
                try:
                    write_structural_block(
                        output, block_id, original_edges, tree
                    )
                except Exception as error:
                    write_semantic_divergence(output, str(error))
                result_count += 1
                del tree, graph

            if stream.read(1):
                raise RuntimeError("trailing data in SPQR stats block stream")
            meter.close()
            output.seek(0)
            output.write(
                header.pack(
                    RESULT_MAGIC,
                    version,
                    meter.elapsed_ns,
                    meter.peak_rss,
                    meter.peak_delta,
                    result_count,
                    *([conversion_ns] if measure_conversion else []),
                )
            )
    finally:
        meter.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"SageMath SPQR stats error: {error}", file=sys.stderr)
        sys.exit(1)
