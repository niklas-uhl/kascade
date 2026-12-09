#pragma once

#include <nlohmann/detail/macro_scope.hpp>
#include <nlohmann/json.hpp>

#include "benchmark_config.hpp"
#include "detail/stats.hpp"
#include "input/generation.hpp"
#include "kascade/configuration.hpp"

NLOHMANN_JSON_SERIALIZE_ENUM(StatsLevel,
                             {{StatsLevel::invalid, nullptr},
                              {StatsLevel::none, "none"},
                              {StatsLevel::basic, "basic"},
                              {StatsLevel::extensive, "extensive"},
                              {StatsLevel::reduced_extensive,
                               "extensive-reduced-output"}})

namespace kascade::input {
NLOHMANN_JSON_SERIALIZE_ENUM(InputProcessing,
                             {{InputProcessing::invalid, nullptr},
                              {InputProcessing::bfs, "bfs"},
                              {InputProcessing::eulertour, "eulertour"},
                              {InputProcessing::eulertour_break_high_degree,
                               "eulertour-break-high-degree"},
                              {InputProcessing::none, "none"}})

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Config, kagen_option_string, input_processing);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(InputDistributionStats,
                                   min_local_size,
                                   max_local_size,
                                   total_size);

}  // namespace kascade::input

namespace kascade {
NLOHMANN_JSON_SERIALIZE_ENUM(Algorithm,
                             {{Algorithm::invalid, nullptr},
                              {Algorithm::GatherChase, "GatherChase"},
                              {Algorithm::PointerDoubling, "PointerDoubling"},
                              {Algorithm::AsyncPointerDoubling, "AsyncPointerDoubling"},
                              {Algorithm::RMAPointerDoubling, "RMAPointerDoubling"},
                              {Algorithm::EulerTour, "EulerTour"},
                              {Algorithm::MPLR, "MPLR"},
                              {Algorithm::SparseRulingSet, "SparseRulingSet"}})
NLOHMANN_JSON_SERIALIZE_ENUM(AggregationLevel,
                             {{AggregationLevel::invalid, nullptr},
                              {AggregationLevel::none, "none"},
                              {AggregationLevel::local, "local"},
                              {AggregationLevel::all, "all"}})

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(AsyncPointerChasingConfig, use_caching);
NLOHMANN_JSON_SERIALIZE_ENUM(RMASyncMode,
                             {{RMASyncMode::invalid, nullptr},
                              {RMASyncMode::fenced, "fenced"},
                              {RMASyncMode::passive_target, "passive_target"}});
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(RMAPointerChasingConfig, sync_mode, batch_size);

NLOHMANN_JSON_SERIALIZE_ENUM(GridCommunicatorMode,
                             {{GridCommunicatorMode::invalid, nullptr},
                              {GridCommunicatorMode::topology_aware, "topology-aware"},
                              {GridCommunicatorMode::balanced, "balanced"}})

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(PointerDoublingConfig,
                                   use_local_preprocessing,
                                   grid_communicator_mode,
                                   use_grid_communication,
                                   use_local_first_request_scheme,
                                   cache_succ_owners,
                                   aggregation_level,
                                   fallback_allgather_size_ratio);

NLOHMANN_JSON_SERIALIZE_ENUM(RulerSelectionStrategy,
                             {{RulerSelectionStrategy::invalid, nullptr},
                              {RulerSelectionStrategy::dehne, "dehne"},
                              {RulerSelectionStrategy::heuristic, "heuristic"},
                              {RulerSelectionStrategy::sanders, "sanders"},
                              {RulerSelectionStrategy::ultimate, "ultimate"},
                              {RulerSelectionStrategy::ultimate_sanders,
                               "ultimate-sanders"},
                              {RulerSelectionStrategy::limit_rounds, "limit-rounds"}});
NLOHMANN_JSON_SERIALIZE_ENUM(RulerPropagationMode,
                             {{RulerPropagationMode::invalid, nullptr},
                              {RulerPropagationMode::pull, "pull"},
                              {RulerPropagationMode::push, "push"}})
NLOHMANN_JSON_SERIALIZE_ENUM(AlltoallAlgorithm,
                             {{AlltoallAlgorithm::invalid, nullptr},
                              {AlltoallAlgorithm::alltoallv, "alltoallv"},
                              {AlltoallAlgorithm::nbx, "nbx"},
                              {AlltoallAlgorithm::pcx, "pcx"}})
NLOHMANN_JSON_SERIALIZE_ENUM(IdleFlush,
                             {{IdleFlush::invalid, nullptr},
                              {IdleFlush::library_default, "default"},
                              {IdleFlush::off, "off"},
                              {IdleFlush::all, "all"},
                              {IdleFlush::stale, "stale"}})
NLOHMANN_JSON_SERIALIZE_ENUM(CreditUnit,
                             {{CreditUnit::invalid, nullptr},
                              {CreditUnit::library_default, "default"},
                              {CreditUnit::elements, "elements"},
                              {CreditUnit::buffers, "buffers"}})
NLOHMANN_JSON_SERIALIZE_ENUM(BriefkastenIndirection,
                             {{BriefkastenIndirection::invalid, nullptr},
                              {BriefkastenIndirection::library_default, "default"},
                              {BriefkastenIndirection::none, "none"},
                              {BriefkastenIndirection::grid, "grid"}})
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(BriefkastenConfig,
                                   local_threshold,
                                   poll_skip_threshold,
                                   idle_flush,
                                   idle_flush_fixed_start,
                                   send_backlog_capacity,
                                   num_request_slots,
                                   complete_all_sends,
                                   credit_unit,
                                   credit_buffers,
                                   indirection);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(SparseRulingSetConfig,
                                   base_algorithm,
                                   sparse_ruling_set_rounds,
                                   ruler_selection,
                                   ruler_propagation_mode,
                                   use_aggregation_in_ruler_propagation,
                                   use_local_contraction,
                                   reverse_list_locality_aware,
                                   use_locality_aware_in_ruler_propagation,
                                   dehne_factor,
                                   heuristic_factor,
                                   sanders_factor,
                                   ultimate_factor,
                                   ultimate_sanders_factor,
                                   round_limit,
                                   cache_owners,
                                   root_gather_threshold,
                                   sync,
                                   sync_locality_aware,
                                   spawn,
                                   no_precompute_rulers,
                                   post_invert,
                                   post_invert_detect_leaves,
                                   briefkasten,
                                   grid_communicator_mode,
                                   use_grid_communication,
                                   use_local_first_request_scheme,
                                   alltoall_algorithm);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(EulerTourConfig,
                                   algorithm,
                                   use_high_degree_handling,
                                   grid_communicator_mode,
                                   use_grid_communication);
}  // namespace kascade

namespace mplr {
NLOHMANN_JSON_SERIALIZE_ENUM(Algorithm,
                             {{Algorithm::invalid, nullptr},
                              {Algorithm::PointerDoubling, "PointerDoubling"},
                              {Algorithm::ForestRulingSet, "ForestRulingSet"}})
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Configuration,
                                   algorithm,
                                   comm_rounds,
                                   recursion_levels,
                                   use_grid,
                                   use_aggregation);
}  // namespace mplr

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(TreeStats, size, max_rank, rank_sum);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(BasicStats,
                                                  num_trees,
                                                  max_rank,
                                                  avg_rank)

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(ExtensiveStats,
                                                  // num_trees,
                                                  num_nontrivial_trees,
                                                  // nontrivial_size_sum,
                                                  max_size,
                                                  avg_size,
                                                  nontrivial_avg_size,
                                                  nontrivial_avg_rank,
                                                  per_tree_stats)

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_ONLY_SERIALIZE(Stats, basic_stats, extensive_stats)

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Config,
                                   num_ranks,
                                   i_mpi_adjust_alltoallv,
                                   git_tag,
                                   output_path,
                                   iterations,
                                   input,
                                   algorithm,
                                   async_pointer_chasing,
                                   rma_pointer_chasing,
                                   pointer_doubling,
                                   sparse_ruling_set,
                                   euler_tour,
                                   mplr,
                                   verify_level,
                                   verify_continue_on_mismatch,
                                   statistics_level)
