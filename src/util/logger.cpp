#include "util/logger.hpp"
#include "util/context.hpp"
#include <spdlog/async.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/daily_file_sink.h>
#include <spdlog/cfg/env.h> 
#include <cstdio>
#include <memory>

namespace {

// spdlog writes stdout unlocked, but std::cout uses it from other threads too,
// so hold the stdio lock for each record to avoid a buffer race
class StdioLockedSink final : public spdlog::sinks::sink
{
public:
    StdioLockedSink(std::shared_ptr<spdlog::sinks::sink> inner, std::FILE *file)
        : inner_(std::move(inner)), file_(file) {}

    void log(const spdlog::details::log_msg &msg) override
    {
        Lock lock(file_);
        inner_->log(msg);
    }

    void flush() override
    {
        Lock lock(file_);
        inner_->flush();
    }

    void set_pattern(const std::string &pattern) override
    {
        inner_->set_pattern(pattern);
    }

    void set_formatter(std::unique_ptr<spdlog::formatter> formatter) override
    {
        inner_->set_formatter(std::move(formatter));
    }

private:
    struct Lock
    {
        explicit Lock(std::FILE *file) : file_(file) { flockfile(file_); }
        ~Lock() { funlockfile(file_); }
        Lock(const Lock &) = delete;
        Lock &operator=(const Lock &) = delete;
        std::FILE *file_;
    };

    std::shared_ptr<spdlog::sinks::sink> inner_;
    std::FILE *file_;
};

std::shared_ptr<spdlog::logger> make_default()
{
    auto console = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    console->set_pattern("[%H:%M:%S.%e] [%^%l%$] %v");
    auto locked_console = std::make_shared<StdioLockedSink>(console, stdout);


    spdlog::init_thread_pool(8192, 1);

    auto lg = std::make_shared<spdlog::async_logger>(
        "default", spdlog::sinks_init_list{locked_console},
        spdlog::thread_pool(),
        spdlog::async_overflow_policy::overrun_oldest);

    lg->set_level(static_cast<spdlog::level::level_enum>(ctx().logLevel));
    spdlog::set_default_logger(lg);
    spdlog::cfg::load_env_levels();
    return lg;
}

auto dummy = make_default();      
} 

void logger::flush() { spdlog::default_logger()->flush(); }
void logger::init()  { }
