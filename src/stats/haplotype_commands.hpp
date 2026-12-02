// Runs stats requests that prepare an index or search it for bubbles.
#pragma once

#include <functional>

#include "stats/requests.hpp"
#include "util/ready_state.hpp"

namespace bubblefinder::stats
{
    using NativeReadyFactory = std::function<bfcore::ready_state::ReadyState(const ReadyRequest &)>;
    // Returns -1 and does nothing for any command or format it does not handle
    int maybe_run_partitioned_native_cli(int argc, char **argv);
    int maybe_run_native_artifact_cli(int argc, char **argv, const NativeReadyFactory &prepare,
                                      const std::function<void()> &solve);
}
