// Builds or loads the index for a run, then writes its SHA256, time and memory use to a report.
#include "util/ready_state.hpp"

#include "util/mem_time.hpp"
#include "util/certificates.hpp"
#include "util/spqr_rust_all.hpp"
#include "util/safe_files.hpp"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace bfcore::ready_state
{
    namespace
    {

        using Clock = std::chrono::steady_clock;

        // Sends the index writer output straight into SHA256, without writing a file
        class Sha256StreamBuffer final : public std::streambuf
        {
          public:
            explicit Sha256StreamBuffer(bfcore::Sha256 &digest) : digest_(digest) {}

          protected:
            std::streamsize xsputn(const char *data, std::streamsize size) override
            {
                if (size <= 0)
                    return 0;
                digest_.update(std::string_view(data, static_cast<std::size_t>(size)));
                return size;
            }

            int_type overflow(int_type value) override
            {
                if (traits_type::eq_int_type(value, traits_type::eof()))
                {
                    return traits_type::not_eof(value);
                }
                const char byte = traits_type::to_char_type(value);
                digest_.update(std::string_view(&byte, 1));
                return value;
            }

            int sync() override { return 0; }

          private:
            bfcore::Sha256 &digest_;
        };

        std::string complete_ready_state_sha256(const spqr_index::IndexedSpqrTree &index)
        {
            bfcore::Sha256 digest;
            Sha256StreamBuffer buffer(digest);
            std::ostream output(&buffer);
            index.save_binary(output);
            output.flush();
            if (!output)
            {
                throw std::runtime_error("failed to hash the complete ready state serialization");
            }
            return digest.finish_hex();
        }

        void require_request(const ReadyStateRequest &request)
        {
            if (request.dataset_id.size() != 3 || request.dataset_id[0] != 'd' ||
                request.dataset_id[1] != '0' || request.dataset_id[2] < '1' ||
                request.dataset_id[2] > '7')
            {
                throw std::invalid_argument("ready state dataset id must be one of d01..d07");
            }
            if (request.input_path.empty())
            {
                throw std::invalid_argument("ready state request needs an input path");
            }
            if (request.report_path.empty() || request.report_path == "-")
            {
                throw std::invalid_argument("ready state request needs a real report path");
            }
            if (request.threads == 0)
            {
                throw std::invalid_argument("ready state request needs at least one thread");
            }
            if (request.input_format != InputFormat::Spqri)
            {
                const InputFormat required =
                    request.dataset_id == "d05" ? InputFormat::Gbz : InputFormat::Gfa;
                if (request.input_format != required)
                {
                    throw std::invalid_argument(
                        request.dataset_id == "d05"
                            ? "ready-state d05 native input must be GBZ, never GFA"
                            : "ready-state d01-d04/d06-d07 native input must be GFA");
                }
            }
        }

        void require_raw_ready_index(const spqr_index::IndexedSpqrTree &index)
        {
            if (!spqr_index::graph_profile_is_raw(index.graph_view))
            {
                throw std::runtime_error("ready state requires the raw SPQR graph profile");
            }
            if (index.graph_node_count() != 0 && !index.has_graph_components())
            {
                throw std::runtime_error(
                    "ready state requires the complete graph-component section");
            }
            if (index.haplotype_paths.empty() != index.haplotype_steps.empty())
            {
                throw std::runtime_error("ready state has an incomplete haplotype section");
            }
        }

        std::uint64_t elapsed_ns(Clock::time_point t0, Clock::time_point t1)
        {
            const auto count =
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            if (count < 0)
                throw std::logic_error("ready-state steady clock moved backwards");
            return static_cast<std::uint64_t>(count);
        }

        std::string json_string(std::string_view value)
        {
            std::ostringstream output;
            output << '"';
            static constexpr char hex[] = "0123456789abcdef";
            for (const unsigned char byte : value)
            {
                switch (byte)
                {
                case '"':
                    output << "\\\"";
                    break;
                case '\\':
                    output << "\\\\";
                    break;
                case '\b':
                    output << "\\b";
                    break;
                case '\f':
                    output << "\\f";
                    break;
                case '\n':
                    output << "\\n";
                    break;
                case '\r':
                    output << "\\r";
                    break;
                case '\t':
                    output << "\\t";
                    break;
                default:
                    if (byte < 0x20u)
                    {
                        output << "\\u00" << hex[(byte >> 4u) & 0x0fu] << hex[byte & 0x0fu];
                    }
                    else
                    {
                        output << static_cast<char>(byte);
                    }
                }
            }
            output << '"';
            return output.str();
        }

        std::string parent_directory(const std::string &path)
        {
            const auto slash = path.find_last_of('/');
            if (slash == std::string::npos)
                return ".";
            if (slash == 0)
                return "/";
            return path.substr(0, slash);
        }

        void write_all(int fd, std::string_view value)
        {
            std::size_t offset = 0;
            while (offset < value.size())
            {
                const ssize_t written = ::write(fd, value.data() + offset, value.size() - offset);
                if (written < 0)
                {
                    if (errno == EINTR)
                        continue;
                    throw std::runtime_error("cannot write ready state receipt: " +
                                             std::string(std::strerror(errno)));
                }
                if (written == 0)
                {
                    throw std::runtime_error("short write of ready state receipt");
                }
                offset += static_cast<std::size_t>(written);
            }
        }

        void fsync_parent(const std::string &path)
        {
            int flags = O_RDONLY;
#ifdef O_DIRECTORY
            flags |= O_DIRECTORY;
#endif
#ifdef O_CLOEXEC
            flags |= O_CLOEXEC;
#endif
            const std::string directory = parent_directory(path);
            const int fd = ::open(directory.c_str(), flags);
            if (fd < 0)
            {
                throw std::runtime_error("cannot open ready-state receipt directory: " +
                                         std::string(std::strerror(errno)));
            }
            const int sync_status = ::fsync(fd);
            const int sync_error = errno;
            const int close_status = ::close(fd);
            if (sync_status != 0)
            {
                throw std::runtime_error("cannot fsync ready-state receipt directory: " +
                                         std::string(std::strerror(sync_error)));
            }
            if (close_status != 0)
            {
                throw std::runtime_error("cannot close ready-state receipt directory: " +
                                         std::string(std::strerror(errno)));
            }
        }

        void publish_noreplace(const std::string &target, std::string_view contents)
        {
            static std::atomic<std::uint64_t> sequence{0};
            const std::string temporary =
                target + ".tmp." + std::to_string(::getpid()) + "." +
                std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));

            int flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_CLOEXEC
            flags |= O_CLOEXEC;
#endif
            int fd = ::open(temporary.c_str(), flags, 0666);
            if (fd < 0)
            {
                throw std::runtime_error("cannot create ready state receipt temporary: " +
                                         std::string(std::strerror(errno)));
            }

            bool linked = false;
            try
            {
                write_all(fd, contents);
                if (::fsync(fd) != 0)
                {
                    throw std::runtime_error("cannot fsync ready state receipt: " +
                                             std::string(std::strerror(errno)));
                }
                if (::close(fd) != 0)
                {
                    fd = -1;
                    throw std::runtime_error("cannot close ready state receipt: " +
                                             std::string(std::strerror(errno)));
                }
                fd = -1;

                // A hard link in the same folder is atomic, never replaces the target and needs no renameat2
                if (::link(temporary.c_str(), target.c_str()) != 0)
                {
                    throw std::runtime_error(
                        "cannot publish ready state receipt without replacement: " + target + ": " +
                        std::string(std::strerror(errno)));
                }
                linked = true;
                if (::unlink(temporary.c_str()) != 0)
                {
                    throw std::runtime_error(
                        "cannot unlink published ready-state receipt temporary: " +
                        std::string(std::strerror(errno)));
                }
                fsync_parent(target);
            }
            catch (...)
            {
                if (fd >= 0)
                    ::close(fd);
                ::unlink(temporary.c_str());
                // Once linked, the target is a complete file on disk, so never delete it during the throw
                (void)linked;
                throw;
            }
        }

        Measurement finish_measurement(Clock::time_point t0, Clock::time_point t1, std::size_t rss0,
                                       std::size_t peak0)
        {
            Measurement measurement;
            measurement.wall_ns = elapsed_ns(t0, t1);
            measurement.current_rss_bytes_before_t0 = rss0;
            measurement.peak_rss_bytes_before_t0 = peak0;
            measurement.current_rss_bytes_after_t1 = memtime::currentRSSBytes();
            measurement.peak_rss_bytes_after_t1 = memtime::peakRSSBytes();
            return measurement;
        }

    }

    NativeBuildWindow::NativeBuildWindow(ReadyStateRequest request) : request_(std::move(request))
    {
        require_request(request_);
        if (request_.input_format == InputFormat::Spqri)
        {
            throw std::invalid_argument("native ready-state window cannot use SPQRI input");
        }
    }

    void begin_native(NativeBuildWindow &window)
    {
        if (window.started_)
        {
            throw std::logic_error("ready-state native ready-state timer was started twice");
        }
        window.current_rss_bytes_before_t0_ = memtime::currentRSSBytes();
        window.peak_rss_bytes_before_t0_ = memtime::peakRSSBytes();
        window.t0_ = Clock::now();
        window.started_ = true;
    }

    void materialize_native_ready_sections(spqr_index::IndexedSpqrTree &index)
    {
        const std::uint32_t node_count = index.graph_node_count();
        const std::uint32_t edge_count = graph_index::require_spqr_count_size(
            index.graph_edges.size(), "ready-state graph-component edge count");
        if (node_count == 0)
            return;

        std::vector<std::uint32_t> parent(node_count);
        std::vector<std::uint8_t> rank(node_count, 0u);
        std::iota(parent.begin(), parent.end(), 0u);
        const auto find_root = [&](std::uint32_t value)
        {
            std::uint32_t root = value;
            while (parent[root] != root)
                root = parent[root];
            while (parent[value] != value)
            {
                const std::uint32_t next = parent[value];
                parent[value] = root;
                value = next;
            }
            return root;
        };
        const auto unite = [&](std::uint32_t left, std::uint32_t right)
        {
            std::uint32_t left_root = find_root(left);
            std::uint32_t right_root = find_root(right);
            if (left_root == right_root)
                return;
            if (rank[left_root] < rank[right_root])
                std::swap(left_root, right_root);
            parent[right_root] = left_root;
            if (rank[left_root] == rank[right_root])
                ++rank[left_root];
        };
        for (const auto &edge : index.graph_edges)
        {
            if (edge.src >= node_count || edge.dst >= node_count)
            {
                throw std::runtime_error("ready-state native graph edge is outside its node table");
            }
            unite(edge.src, edge.dst);
        }

        std::vector<std::uint32_t> root_to_component(node_count, spqr_index::invalid_id);
        std::vector<std::uint32_t> node_component(node_count, spqr_index::invalid_id);
        std::uint32_t component_count = 0;
        for (std::uint32_t node = 0; node < node_count; ++node)
        {
            const std::uint32_t root = find_root(node);
            std::uint32_t &component = root_to_component[root];
            if (component == spqr_index::invalid_id)
                component = component_count++;
            node_component[node] = component;
        }

        index.graph_components.assign(component_count, {});
        for (std::uint32_t node = 0; node < node_count; ++node)
        {
            ++index.graph_components[node_component[node]].node_end;
        }
        for (const auto &edge : index.graph_edges)
        {
            ++index.graph_components[node_component[edge.src]].edge_end;
        }
        std::uint32_t node_begin = 0;
        std::uint32_t edge_begin = 0;
        for (auto &component : index.graph_components)
        {
            const std::uint32_t nodes = component.node_end;
            const std::uint32_t edges = component.edge_end;
            component.node_begin = node_begin;
            component.node_end = node_begin + nodes;
            component.edge_begin = edge_begin;
            component.edge_end = edge_begin + edges;
            node_begin = component.node_end;
            edge_begin = component.edge_end;
        }

        index.graph_component_nodes_identity = true;
        for (std::uint32_t node = 0; node < node_count; ++node)
        {
            const auto &component = index.graph_components[node_component[node]];
            if (node < component.node_begin || node >= component.node_end)
            {
                index.graph_component_nodes_identity = false;
                break;
            }
        }
        index.graph_component_edges_identity = true;
        for (std::uint32_t edge_id = 0; edge_id < edge_count; ++edge_id)
        {
            const auto &edge = index.graph_edges[edge_id];
            const auto &component = index.graph_components[node_component[edge.src]];
            if (edge_id < component.edge_begin || edge_id >= component.edge_end)
            {
                index.graph_component_edges_identity = false;
                break;
            }
        }

        index.graph_component_nodes.clear();
        index.graph_component_edges.clear();
        std::vector<std::uint32_t> node_cursor(component_count);
        std::vector<std::uint32_t> edge_cursor(component_count);
        for (std::uint32_t component = 0; component < component_count; ++component)
        {
            node_cursor[component] = index.graph_components[component].node_begin;
            edge_cursor[component] = index.graph_components[component].edge_begin;
        }
        if (!index.graph_component_nodes_identity)
        {
            index.graph_component_nodes.resize(node_count);
            for (std::uint32_t node = 0; node < node_count; ++node)
            {
                index.graph_component_nodes[node_cursor[node_component[node]]++] = node;
            }
        }
        if (!index.graph_component_edges_identity)
        {
            index.graph_component_edges.resize(edge_count);
            for (std::uint32_t edge_id = 0; edge_id < edge_count; ++edge_id)
            {
                const auto &edge = index.graph_edges[edge_id];
                index.graph_component_edges[edge_cursor[node_component[edge.src]]++] = edge_id;
            }
        }
    }

    ReadyState finish_native(std::unique_ptr<spqr_index::IndexedSpqrTree> index,
                             NativeBuildWindow window)
    {
        const auto t1 = Clock::now();
        const Measurement measurement = finish_measurement(
            window.t0_, t1, window.current_rss_bytes_before_t0_, window.peak_rss_bytes_before_t0_);

        if (!window.started_)
        {
            throw std::logic_error("ready-state native ready-state timer was never started");
        }
        if (!index)
            throw std::logic_error("ready-state native builder returned no index");
        require_raw_ready_index(*index);

        ReadyState state;
        state.request = std::move(window.request_);
        state.route = Route::NativeSource;
        state.measurement = measurement;
        state.index = std::move(index);
        state.source_transients_released_before_t1 = true;
        return state;
    }

    ReadyState load_spqri(ReadyStateRequest request)
    {
        require_request(request);
        if (request.input_format != InputFormat::Spqri)
        {
            throw std::invalid_argument("ready-state SPQRI loader requires SPQRI input");
        }

        const std::string worker_count = std::to_string(request.threads);
        ::setenv("BF_SPQRI_SECTION_WORKERS", worker_count.c_str(), 1);
        ::setenv("BF_SPQRI_IO_WORKERS", worker_count.c_str(), 1);
        ::spqr_set_thread_count(request.threads);

        spqr_index::LoadOptions load_options;
        load_options.skip_graph_edge_tables = false;
        load_options.skip_graph_edge_tables_for_oriented_views = false;
        load_options.skip_graph_node_degrees = false;
        load_options.skip_real_edge_types = false;
        load_options.graph_only = false;
        load_options.load_graph_components = true;
        load_options.load_haplotypes = true;
        load_options.skip_macro_tree_cache = false;
        load_options.strict_linear_direct = false;
        load_options.eager_graph_node_name_lookup = false;
        load_options.eager_block_hash_lookup = false;
        load_options.prefer_precomputed_graph_node_numeric_lookup = false;

        const std::size_t rss0 = memtime::currentRSSBytes();
        const std::size_t peak0 = memtime::peakRSSBytes();
        const auto t0 = Clock::now();
        auto loaded_index =
            spqr_index::IndexedSpqrTree::load_binary(request.input_path, load_options);
        const auto t1 = Clock::now();
        const Measurement measurement = finish_measurement(t0, t1, rss0, peak0);

        // everything below is outside the timed load on purpose
        require_raw_ready_index(loaded_index);
        auto index = std::make_unique<spqr_index::IndexedSpqrTree>(std::move(loaded_index));

        ReadyState state;
        state.request = std::move(request);
        state.route = Route::SpqriLoad;
        state.measurement = measurement;
        state.index = std::move(index);
        state.source_transients_released_before_t1 = true;
        return state;
    }

    void write_receipt(const ReadyState &state)
    {
        if (!state.index)
        {
            throw std::logic_error("cannot certify an empty ready state");
        }

        const std::string ready_state_sha256 = complete_ready_state_sha256(*state.index);
        const auto certificate =
            bfcore::spqri_certificate::canonical_certificate_from_index(*state.index);
        const auto &index = *state.index;

        std::ostringstream output;
        output << "{\"schema\":\"bubblefinder-ready-state/1.0.0\","
                  "\"completed\":true,\"dataset_id\":"
               << json_string(state.request.dataset_id)
               << ",\"route\":" << json_string(route_name(state.route))
               << ",\"input_format\":" << json_string(input_format_name(state.request.input_format))
               << ",\"input_path\":" << json_string(state.request.input_path)
               << ",\"threads\":" << state.request.threads
               << ",\"measurement_contract\":{"
                  "\"clock\":\"std::chrono::steady_clock\","
                  "\"timed_operation\":"
               << json_string(state.route == Route::NativeSource
                                  ? "read_source__build_raw_index__release_source_transients"
                                  : "IndexedSpqrTree::load_binary")
               << ",\"hash_inside_timed_window\":false,"
                  "\"validation_inside_timed_window\":false,"
                  "\"receipt_publication_inside_timed_window\":false,"
                  "\"rss_samples\":\"immediately_before_t0_and_immediately_after_t1\"},"
                  "\"metrics\":{\"wall_ns\":"
               << state.measurement.wall_ns << ",\"current_rss_bytes_before_t0\":"
               << state.measurement.current_rss_bytes_before_t0
               << ",\"peak_rss_bytes_before_t0\":" << state.measurement.peak_rss_bytes_before_t0
               << ",\"current_rss_bytes_after_t1\":" << state.measurement.current_rss_bytes_after_t1
               << ",\"peak_rss_bytes_after_t1\":" << state.measurement.peak_rss_bytes_after_t1
               << "},\"ready_state_contract\":{"
                  "\"object_type\":\"spqr_index::IndexedSpqrTree\","
                  "\"ownership\":\"unique_ptr\","
                  "\"graph_profile\":\"raw\","
                  "\"runtime_indices_built\":true,"
                  "\"graph_components_loaded\":true,"
                  "\"haplotypes_loaded\":true,"
                  "\"source_transients_released_before_t1\":"
               << (state.source_transients_released_before_t1 ? "true" : "false")
               << ",\"serialized_inside_timed_window\":false},"
                  "\"postcondition\":{"
                  "\"kind\":\"complete-indexed-spqri-v34\","
                  "\"ready_state_sha256\":"
               << json_string(ready_state_sha256)
               << ",\"spqr_certificate_sha256\":" << json_string(certificate.semantic_sha256)
               << ",\"counts\":{\"nodes\":" << index.graph_node_count()
               << ",\"edges\":" << index.graph_edge_count()
               << ",\"components\":" << index.component_count()
               << ",\"blocks\":" << index.block_count()
               << ",\"graph_component_records\":" << index.graph_components.size()
               << ",\"haplotype_paths\":" << index.haplotype_paths.size()
               << ",\"haplotype_steps\":" << index.haplotype_steps.size()
               << "}},"
                  "\"post_t1_checks\":{\"raw_profile_validated\":true,"
                  "\"complete_ready_state_hash_computed\":true,"
                  "\"canonical_certificate_computed\":true,"
                  "\"receipt_published_noreplace\":true}}\n";

        publish_noreplace(state.request.report_path, output.str());
    }

    const char *input_format_name(InputFormat format) noexcept
    {
        switch (format)
        {
        case InputFormat::Gfa:
            return "GFA";
        case InputFormat::Gbz:
            return "GBZ";
        case InputFormat::Spqri:
            return "SPQRI";
        }
        return "UNKNOWN";
    }

    const char *route_name(Route route) noexcept
    {
        switch (route)
        {
        case Route::NativeSource:
            return "native_source";
        case Route::SpqriLoad:
            return "spqri_load";
        }
        return "unknown";
    }

}
