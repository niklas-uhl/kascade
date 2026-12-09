#include "parsing.hpp"

#include <charconv>
#include <cstdlib>
#include <iostream>

#include <CLI/CLI.hpp>
#include <kamping/collectives/bcast.hpp>
#include <kamping/communicator.hpp>
#include <kamping/named_parameters.hpp>
#include <nlohmann/json.hpp>

#include "./benchmark_config.hpp"
#include "./serialization.hpp"  // IWYU pragma: keep
#include "CLI/CLI.hpp"
#include "kascade/configuration.hpp"

auto lexical_cast(const std::string& input, StatsLevel& stats_level) -> bool {
  nlohmann::json input_json = input;
  stats_level = input_json.template get<StatsLevel>();
  return stats_level != StatsLevel::invalid;
}

namespace kascade {

auto lexical_cast(const std::string& input, Algorithm& algo) -> bool {
  nlohmann::json input_json = input;
  algo = input_json.template get<Algorithm>();
  return algo != Algorithm::invalid;
}

auto lexical_cast(const std::string& input, AggregationLevel& aggregation_level) -> bool {
  nlohmann::json input_json = input;
  aggregation_level = input_json.template get<kascade::AggregationLevel>();
  return aggregation_level != kascade::AggregationLevel::invalid;
}
auto lexical_cast(const std::string& input, RMASyncMode& sync_mode) -> bool {
  nlohmann::json input_json = input;
  sync_mode = input_json.template get<kascade::RMASyncMode>();
  return sync_mode != kascade::RMASyncMode::invalid;
}

auto lexical_cast(const std::string& input, GridCommunicatorMode& grid_mode) -> bool {
  nlohmann::json input_json = input;
  grid_mode = input_json.template get<kascade::GridCommunicatorMode>();
  return grid_mode != kascade::GridCommunicatorMode::invalid;
}
auto lexical_cast(const std::string& input,
                  RulerSelectionStrategy& ruler_selection_strategy) -> bool {
  nlohmann::json input_json = input;
  ruler_selection_strategy = input_json.template get<kascade::RulerSelectionStrategy>();
  return ruler_selection_strategy != kascade::RulerSelectionStrategy::invalid;
}
auto lexical_cast(const std::string& input, RulerPropagationMode& ruler_propagation_mode)
    -> bool {
  nlohmann::json input_json = input;
  ruler_propagation_mode = input_json.template get<kascade::RulerPropagationMode>();
  return ruler_propagation_mode != kascade::RulerPropagationMode::invalid;
}
auto lexical_cast(const std::string& input, AlltoallAlgorithm& alltoall_algorithm)
    -> bool {
  nlohmann::json input_json = input;
  alltoall_algorithm = input_json.template get<kascade::AlltoallAlgorithm>();
  return alltoall_algorithm != kascade::AlltoallAlgorithm::invalid;
}
auto lexical_cast(const std::string& input, IdleFlush& idle_flush) -> bool {
  nlohmann::json input_json = input;
  idle_flush = input_json.template get<kascade::IdleFlush>();
  return idle_flush != kascade::IdleFlush::invalid;
}
auto lexical_cast(const std::string& input, CreditUnit& credit_unit) -> bool {
  nlohmann::json input_json = input;
  credit_unit = input_json.template get<kascade::CreditUnit>();
  return credit_unit != kascade::CreditUnit::invalid;
}
auto lexical_cast(const std::string& input, BriefkastenIndirection& indirection) -> bool {
  nlohmann::json input_json = input;
  indirection = input_json.template get<kascade::BriefkastenIndirection>();
  return indirection != kascade::BriefkastenIndirection::invalid;
}

namespace input {
auto lexical_cast(const std::string& input, InputProcessing& processing) -> bool {
  nlohmann::json input_json = input;
  processing = input_json.template get<kascade::input::InputProcessing>();
  return processing != kascade::input::InputProcessing::invalid;
}
}  // namespace input
}  // namespace kascade

namespace mplr {
auto lexical_cast(const std::string& input, Algorithm& algorithm) -> bool {
  nlohmann::json input_json = input;
  algorithm = input_json.template get<mplr::Algorithm>();
  return algorithm != mplr::Algorithm::invalid;
}
}  // namespace mplr

namespace {
namespace {
template <std::integral T>
auto parse_integral_or_inf(std::string_view input, T& out) -> bool {
  if (input == "inf" || input == "INF") {
    out = std::numeric_limits<T>::max();
    return true;
  }

  auto [ptr, ec] = std::from_chars(input.begin(), input.end(), out);
  return ec == std::errc{} && ptr == input.end();
}
}  // namespace
}  // namespace

auto parse_args(std::span<char*> args) -> Config {
  Config config;
  CLI::App app;
  app.option_defaults()->always_capture_default();
  app.add_option("--kagen_option_string", config.input.kagen_option_string)->required();
  app.add_option("--input-processing", config.input.input_processing)->required();
  app.add_option("--iterations", config.iterations);
  app.add_option("--output-file", config.output_path);
  app.add_option("--algorithm", config.algorithm)->required();
  app.add_option("--verify-level", config.verify_level);
  app.add_flag("--verify-continue-on-mismatch", config.verify_continue_on_mismatch);
  app.add_option("--statistics-level", config.statistics_level);

  // async pointer doubling
  app.add_flag("--async-pointer-chasing-use-caching",
               config.async_pointer_chasing.use_caching);
  // RMA poiner doubling
  app.add_option("--rma-pointer-chasing-sync-mode", config.rma_pointer_chasing.sync_mode);
  app.add_option_function<std::string>(
      "--rma-pointer-chasing-batch-size", [&](const std::string& value) {
        std::size_t parsed{};
        if (!parse_integral_or_inf(value, parsed)) {
          throw CLI::ValidationError("--rma-pointer-chasing-batch-size",
                                     "Expected a non-negative integer or 'inf'");
        }
        config.rma_pointer_chasing.batch_size = parsed;
      });
  app.add_flag(
         "--pointer-doubling-use-local-preprocessing,!--pointer-doubling-use-no-local-"
         "preprocessing",
         config.pointer_doubling.use_local_preprocessing)
      ->group("Pointer Doubling");
  app.add_flag(
         "--pointer-doubling-use-succ-owner-caching,!--pointer-doubling-use-no-succ-"
         "owner-caching",
         config.pointer_doubling.cache_succ_owners)
      ->group("Pointer Doubling");
  app.add_flag(
         "--pointer-doubling-use-local-first-request-scheme,!--pointer-doubling-use-no-"
         "local-first-request-scheme",
         config.pointer_doubling.use_local_first_request_scheme)
      ->group("Pointer Doubling");
  app.add_option("--pointer-doubling-aggregation-level",
                 config.pointer_doubling.aggregation_level)
      ->group("Pointer Doubling");
  app.add_option("--pointer-doubling-fallback-allgather-size-ratio",
                 config.pointer_doubling.fallback_allgather_size_ratio)
      ->group("Pointer Doubling");
  auto* opt_pointer_doubling_use_grid =
      app.add_flag("--pointer-doubling-use-grid-communication",
                   config.pointer_doubling.use_grid_communication)
          ->group("Pointer Doubling");

  // due to legacy reasons the communicator mode option has some side-effects ...
  auto handle_grid_communicator_mode_option =
      [](std::string const& str, std::string const& name,
         kascade::GridCommunicatorMode& mode, bool& grid_comm_flag) {
        if (!lexical_cast(str, mode)) {
          throw CLI::ValidationError(name, str + " is not a valid communicator mode!");
        }
        switch (mode) {
          case kascade::GridCommunicatorMode::topology_aware:
          case kascade::GridCommunicatorMode::balanced:
            grid_comm_flag = true;
            break;
          default:
            break;
        }
      };
  auto* opt_pointer_doubling_grid_mode =
      app.add_option_function<std::string>(
             "--pointer-doubling-grid-communicator-mode",
             [&](const std::string& str) {
               handle_grid_communicator_mode_option(
                   str, "--pointer-doubling-grid-communicator-mode",
                   config.pointer_doubling.grid_communicator_mode,
                   config.pointer_doubling.use_grid_communication);
             })
          ->group("Pointer Doubling");

  opt_pointer_doubling_use_grid->excludes(opt_pointer_doubling_grid_mode);
  opt_pointer_doubling_grid_mode->excludes(opt_pointer_doubling_use_grid);

  app.add_option("--sparse-ruling-set-base-algorithm",
                 config.sparse_ruling_set.base_algorithm)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-sparse-ruling-set-rounds",
                 config.sparse_ruling_set.sparse_ruling_set_rounds)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-ruler-selection",
                 config.sparse_ruling_set.ruler_selection)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-ruler-propagation-mode",
                 config.sparse_ruling_set.ruler_propagation_mode)
      ->group("Sparse Ruling Set");

  app.add_flag("--sparse-ruling-set-ruler-propagation-use-aggregation",
               config.sparse_ruling_set.use_aggregation_in_ruler_propagation)
      ->group("Sparse Ruling Set");
  app.add_flag("--sparse-ruling-set-use-local-contraction",
               config.sparse_ruling_set.use_local_contraction)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-dehne-factor",
                 config.sparse_ruling_set.dehne_factor)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-heuristic-factor",
                 config.sparse_ruling_set.heuristic_factor)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-sanders-factor",
                 config.sparse_ruling_set.sanders_factor)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-ultimate-factor",
                 config.sparse_ruling_set.ultimate_factor)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-ultimate-sanders-factor",
                 config.sparse_ruling_set.ultimate_sanders_factor)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-round-limit", config.sparse_ruling_set.round_limit)
      ->group("Sparse Ruling Set");
  app.add_flag("--sparse-ruling-set-cache-owners", config.sparse_ruling_set.cache_owners)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-root-gather-threshold",
                 config.sparse_ruling_set.root_gather_threshold)
      ->group("Sparse Ruling Set");
  app.add_flag("--sparse-ruling-set-sync,!--sparse-ruling-set-async",
               config.sparse_ruling_set.sync)
      ->group("Sparse Ruling Set");
  app.add_flag("--sparse-ruling-set-sync-locality-aware",
               config.sparse_ruling_set.sync_locality_aware)
      ->group("Sparse Ruling Set");
  app.add_flag(
         "--sparse-ruling-set-reverse-list-locality-aware,!--sparse-ruling-set-reverse-"
         "list-no-locality-aware",
         config.sparse_ruling_set.reverse_list_locality_aware)
      ->group("Sparse Ruling Set");
  app.add_flag("--sparse-ruling-set-spawn", config.sparse_ruling_set.spawn)
      ->group("Sparse Ruling Set");
  app.add_flag("--sparse-ruling-set-no-precompute-rulers",
               config.sparse_ruling_set.no_precompute_rulers)
      ->group("Sparse Ruling Set");
  app.add_flag("--sparse-ruling-set-post-invert", config.sparse_ruling_set.post_invert)
      ->group("Sparse Ruling Set");
  app.add_flag("--sparse-ruling-set-post-invert-detect-leaves",
               config.sparse_ruling_set.post_invert_detect_leaves)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-briefkasten-local-threshold",
                 config.sparse_ruling_set.briefkasten.local_threshold)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-briefkasten-poll-skip-threshold",
                 config.sparse_ruling_set.briefkasten.poll_skip_threshold)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-briefkasten-idle-flush",
                 config.sparse_ruling_set.briefkasten.idle_flush,
                 "default|off|all|stale")
      ->group("Sparse Ruling Set");
  app.add_flag("--sparse-ruling-set-briefkasten-idle-flush-fixed-start",
               config.sparse_ruling_set.briefkasten.idle_flush_fixed_start)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-briefkasten-request-slots",
                 config.sparse_ruling_set.briefkasten.num_request_slots,
                 "MPI request slots, 0: library default")
      ->check(CLI::NonNegativeNumber)
      ->group("Sparse Ruling Set");
  app.add_flag("--sparse-ruling-set-briefkasten-complete-all-sends",
               config.sparse_ruling_set.briefkasten.complete_all_sends)
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-briefkasten-credit-unit",
                 config.sparse_ruling_set.briefkasten.credit_unit,
                 "default|elements|buffers")
      ->group("Sparse Ruling Set");
  // shorthand for --sparse-ruling-set-briefkasten-credit-unit buffers (suites before briefkasten v0.6.0)
  app.add_flag_callback(
         "--sparse-ruling-set-briefkasten-buffer-credits",
         [&config]() { config.sparse_ruling_set.briefkasten.credit_unit = kascade::CreditUnit::buffers; })
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-briefkasten-credit-buffers",
                 config.sparse_ruling_set.briefkasten.credit_buffers,
                 "credit window per peer in buffers, 0: library default")
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-briefkasten-send-backlog-capacity",
                 config.sparse_ruling_set.briefkasten.send_backlog_capacity,
                 "default|comm-size|<number>")
      ->check([](const std::string& value) -> std::string {
        if (value == "default" || value == "comm-size") {
          return {};
        }
        std::size_t parsed = 0;
        auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), parsed);
        if (ec != std::errc{} || ptr != value.data() + value.size()) {
          return "expected default, comm-size or a number";
        }
        return {};
      })
      ->group("Sparse Ruling Set");
  app.add_option("--sparse-ruling-set-briefkasten-indirection",
                 config.sparse_ruling_set.briefkasten.indirection,
                 "default|none|grid (default: follow --sparse-ruling-set-use-grid-communication)")
      ->group("Sparse Ruling Set");
  auto* opt_sparse_ruling_set_use_grid =
      app.add_flag("--sparse-ruling-set-use-grid-communication",
                   config.sparse_ruling_set.use_grid_communication)
          ->group("Sparse Ruling Set");
  auto* opt_sparse_ruling_set_grid_mode =
      app.add_option_function<std::string>(
             "--sparse-ruling-set-grid-communicator-mode",
             [&](const std::string& str) {
               handle_grid_communicator_mode_option(
                   str, "--sparse-ruling-set-grid-communicator-mode",
                   config.sparse_ruling_set.grid_communicator_mode,
                   config.sparse_ruling_set.use_grid_communication);
             })
          ->group("Sparse Ruling Set");
  app.add_flag(
         "--sparse-ruling-set-ruler-propagation-locality-aware,!--sparse-ruling-set-"
         "ruler-propagation-no-locality-aware",
         config.sparse_ruling_set.use_locality_aware_in_ruler_propagation)
      ->group("Sparse Ruling Set");

  auto* opt_sparse_ruling_set_alltoall_algorithm =
      app.add_option("--sparse-ruling-set-alltoall-algorithm",
                     config.sparse_ruling_set.alltoall_algorithm)
          ->group("Sparse Ruling Set");
  // shorthand for `--sparse-ruling-set-alltoall-algorithm nbx`, used by older suites
  auto* opt_sparse_ruling_set_use_sparse_alltoall =
      app.add_flag_callback("--sparse-ruling-set-use-sparse-alltoall",
                            [&config]() {
                              config.sparse_ruling_set.alltoall_algorithm =
                                  kascade::AlltoallAlgorithm::nbx;
                            })
          ->group("Sparse Ruling Set");

  opt_sparse_ruling_set_use_grid->excludes(opt_sparse_ruling_set_grid_mode);
  opt_sparse_ruling_set_use_sparse_alltoall->excludes(
      opt_sparse_ruling_set_alltoall_algorithm);
  opt_sparse_ruling_set_grid_mode->excludes(opt_sparse_ruling_set_use_grid);
  app.add_flag(
         "--sparse-ruling-set-use-local-first-request-scheme,!--sparse-ruling-set-use-no-"
         "local-first-request-scheme",
         config.sparse_ruling_set.use_local_first_request_scheme)
      ->group("Sparse Ruling Set");

  app.add_option("--mplr-algorithm", config.mplr.algorithm)->group("MPLR");
  app.add_option("--mplr-rounds", config.mplr.comm_rounds)->group("MPLR");
  app.add_option("--mplr-recursion-levels", config.mplr.recursion_levels)->group("MPLR");
  app.add_flag("--mplr-use-grid-communication", config.mplr.use_grid)->group("MPLR");
  app.add_flag("--mplr-use-aggregation", config.mplr.use_aggregation)->group("MPLR");
  app.add_option("--eulertour-algorithm", config.euler_tour.algorithm);
  app.add_flag("--eulertour-use-high-degree-handling",
               config.euler_tour.use_high_degree_handling);
  auto* opt_euler_tour_use_grid = app.add_flag("--eulertour-use-grid-communication",
                                               config.euler_tour.use_grid_communication)
                                      ->group("Eulertour");
  auto* opt_euler_tour_set_grid_mode =
      app.add_option_function<std::string>(
             "--eulertour-grid-communicator-mode",
             [&](const std::string& str) {
               handle_grid_communicator_mode_option(
                   str, "--eulertour-grid-communicator-mode",
                   config.euler_tour.grid_communicator_mode,
                   config.euler_tour.use_grid_communication);
             })
          ->group("Eulertour");
  opt_euler_tour_use_grid->excludes(opt_euler_tour_set_grid_mode);
  opt_euler_tour_set_grid_mode->excludes(opt_euler_tour_use_grid);

  try {
    app.parse(static_cast<int>(args.size()), args.data());
  } catch (const CLI ::ParseError& e) {
    int errcode = 0;
    if (kamping::comm_world().is_root()) {
      errcode = app.exit(e);
    }
    kamping::comm_world().bcast(kamping::params::send_recv_buf(errcode));
    std::exit(errcode);
  };

  // Cannot do this within option parsing? Aggregation level and grid_communication should
  // not be mutually exclusive
  if (config.pointer_doubling.aggregation_level == kascade::AggregationLevel::all) {
    config.pointer_doubling.use_grid_communication = true;
  }
  if (config.sparse_ruling_set.use_grid_communication &&
      config.sparse_ruling_set.alltoall_algorithm !=
          kascade::AlltoallAlgorithm::alltoallv) {
    std::cerr << "Sparse ruling set: grid communication can only be combined with "
                 "--sparse-ruling-set-alltoall-algorithm alltoallv\n";
    std::exit(1);
  }

  return config;
}
