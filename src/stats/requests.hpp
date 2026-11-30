namespace bubblefinder::stats
{

    struct ReadyRequest
    {
        std::string input, report, label;
        std::uint32_t threads = 1;
        bool haplotypes = false;
    };
    using ReadyRunner = std::function<std::string(const ReadyRequest &)>;
    int maybe_run_ready_cli(int argc, char **argv, const ReadyRunner &run);
    int maybe_run_backend_preparation_cli(int argc, char **argv);

    class CompressionRequest
    {
      public:
        static std::unique_ptr<CompressionRequest> parse(int argc, char **argv);
        ~CompressionRequest();
        std::vector<char *> &argv() { return argv_; }
        void prepare(std::string_view actual_mode);
        void finish();

      private:
        std::string input_, report_, mode_ = "on", input_sha_, binary_sha_, edge_counts_;
        std::string temporary_output_;
        std::vector<std::string> locks_, arguments_;
        std::vector<char *> argv_;
    };

    class ProductionBuildRequest
    {
      public:
        static std::unique_ptr<ProductionBuildRequest> parse(int argc, char **argv);
        static bool source_carriers_requested() noexcept;
        ~ProductionBuildRequest();
        std::vector<char *> &argv() { return argv_; }
        void finish();

      private:
        ProductionBuildRequest() = default;
        std::string input_, source_sha_, input_identity_, output_, report_, progress_;
        std::string profile_, directed_, stage_, staged_index_, staged_progress_;
        std::vector<std::string> locks_, arguments_;
        std::vector<char *> argv_;
        std::uint32_t threads_ = 1;
        bool complete_ = false;
        std::chrono::steady_clock::time_point start_;
    };

    // Hooks only used by stats query --analysis snarls, on the dispatcher thread
    // Null by default, so normal commands do nothing here
    struct QueryEndpointHooks
    {
        void (*read_ready)(const char *) = nullptr;
        bool (*output_begin)(const std::string &, const char *, const char *, bool, bool) = nullptr;
        void (*output_end)() noexcept = nullptr;
    };
    inline QueryEndpointHooks query_endpoint_hooks{};

    // Optional export of all pairs expanded from cliques. An output path does not filter them
    inline bool query_expanded_pairs = false;
    inline bool query_expanded_pair_output_completed = false;
    inline bool query_count_unique_pairs = false;
    inline bool query_unique_pairs_completed = false;
    inline std::uint64_t query_unique_pairs = 0;
    inline std::uint64_t query_unique_count_ns = 0;
    // optional temp file for the standalone counter, never part of the index
    inline std::string query_factors_output;
    inline bool query_factors_completed = false;
    inline std::uint64_t query_factors_export_ns = 0;
    // temp path for endpoint_haplotypes.tsv. An existing file is never replaced
    inline std::string query_endpoint_haplotypes_output;

    inline void query_endpoint_read_ready(const char *scope)
    {
        if (query_endpoint_hooks.read_ready)
            query_endpoint_hooks.read_ready(scope);
    }
    class QueryEndpointOutputScope
    {
      public:
        QueryEndpointOutputScope(const std::string &output_path, const char *route,
                                 const char *scope, bool combined = true,
                                 bool recomposition = false)
        {
            if (query_endpoint_hooks.output_begin)
                active_ = query_endpoint_hooks.output_begin(output_path, route, scope, combined,
                                                            recomposition);
        }
        ~QueryEndpointOutputScope() { finish(); }
        void finish() noexcept
        {
            if (!active_)
                return;
            active_ = false;
            if (query_endpoint_hooks.output_end)
                query_endpoint_hooks.output_end();
        }
        QueryEndpointOutputScope(const QueryEndpointOutputScope &) = delete;
        QueryEndpointOutputScope &operator=(const QueryEndpointOutputScope &) = delete;

      private:
        bool active_ = false;
    };

    class QueryRequest
    {
      public:
        static std::unique_ptr<QueryRequest> parse(int argc, char **argv);
        ~QueryRequest();
        std::vector<char *> &argv() { return argv_; }
        void finish();

      private:
        static void endpoint_read_ready(const char *scope);
        static bool endpoint_output_begin(const std::string &output_path, const char *route,
                                          const char *scope, bool combined, bool recomposition);
        static void endpoint_output_end() noexcept;
        QueryRequest() = default;
        std::string input_, output_, report_, analysis_, result_tmp_, report_tmp_;
        std::string compression_mode_;
        std::string minimality_mode_;
        std::string factors_output_, factors_tmp_;
        std::string endpoint_haplotypes_output_, endpoint_haplotypes_tmp_;
        bool compression_collection_ = false;
        bool expanded_pairs_ = false;
        bool count_unique_pairs_ = false;
        std::vector<std::string> locks_, arguments_;
        std::vector<char *> argv_;
        std::uint32_t threads_ = 1;
        std::chrono::steady_clock::time_point start_;
        std::chrono::steady_clock::time_point read_ready_, output_begin_, output_end_;
        std::string endpoint_route_, endpoint_output_scope_, endpoint_read_scope_;
        bool endpoint_read_ready_ = false, endpoint_output_started_ = false;
        bool endpoint_output_finished_ = false, endpoint_combined_ = true;
        bool endpoint_recomposition_ = false;
    };
}
