// Parses and checks the arguments of the stats commands.
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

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

    class ProductionBuildRequest
    {
      public:
        static std::unique_ptr<ProductionBuildRequest> parse(int argc, char **argv);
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

    // runs one query through the normal command code, and lives until successful_exit
    class QueryRequest
    {
      public:
        static std::unique_ptr<QueryRequest> parse(int argc, char **argv);
        ~QueryRequest();
        std::vector<char *> &argv() { return argv_; }
        void finish();

      private:
        QueryRequest() = default;
        std::string input_, output_, report_, analysis_, result_tmp_, report_tmp_;
        std::string compression_mode_;
        bool compression_collection_ = false;
        std::vector<std::string> locks_, arguments_;
        std::vector<char *> argv_;
        std::uint32_t threads_ = 1;
        std::chrono::steady_clock::time_point start_;
    };
}
