#!/usr/bin/env python3
"""SageMath runner for BubbleFinder's common SPQR block stream."""

import os
import resource
import struct
import sys
import threading
import time

from sage.all import Graph
from sage.graphs.connectivity import TriconnectivitySPQR

BLOCK_MAGIC = b"BFSPQRB\0"
RESULT_MAGIC = b"BFSPQRS\0"
BLOCK_HEADER = struct.Struct("<8sIQ")
BLOCK = struct.Struct("<QQ")
EDGE = struct.Struct("<QQ")
RESULT_HEADER = struct.Struct("<8sIQQQQ")
RESULT_BLOCK = struct.Struct("<QQQQQQQ")
CHUNK_EDGES = 1 << 16
RSS_SAMPLE_SECONDS = 0.002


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


def main():
    if len(sys.argv) != 3:
        raise RuntimeError("usage: BubbleFinder-spqr-sage <blocks.bin> <result.bin>")

    meter = DecompositionMeter()
    try:
        with open(sys.argv[1], "rb") as stream, open(sys.argv[2], "w+b") as output:
            magic, version, block_count = BLOCK_HEADER.unpack(
                read_exact(stream, BLOCK_HEADER.size)
            )
            if magic != BLOCK_MAGIC or version != 1:
                raise RuntimeError("unsupported SPQR stats block stream")
            output.write(RESULT_HEADER.pack(RESULT_MAGIC, 2, 0, 0, 0, 0))

            result_count = 0
            for block_id in range(block_count):
                node_count, edge_count = BLOCK.unpack(read_exact(stream, BLOCK.size))
                if not (node_count >= 3 or (node_count == 2 and edge_count >= 3)):
                    skip_exact(stream, edge_count * EDGE.size)
                    continue

                graph = Graph(multiedges=True, loops=False)
                graph.add_vertices(range(node_count))
                remaining = edge_count
                while remaining:
                    count = min(remaining, CHUNK_EDGES)
                    data = read_exact(stream, count * EDGE.size)
                    edges = list(EDGE.iter_unpack(data))
                    if any(u >= node_count or v >= node_count or u == v for u, v in edges):
                        raise RuntimeError("invalid edge in SPQR stats block stream")
                    graph.add_edges(edges)
                    remaining -= count
                    del data, edges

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
                result_count += 1
                del tree, graph

            if stream.read(1):
                raise RuntimeError("trailing data in SPQR stats block stream")
            meter.close()
            output.seek(0)
            output.write(
                RESULT_HEADER.pack(
                    RESULT_MAGIC,
                    2,
                    meter.elapsed_ns,
                    meter.peak_rss,
                    meter.peak_delta,
                    result_count,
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
