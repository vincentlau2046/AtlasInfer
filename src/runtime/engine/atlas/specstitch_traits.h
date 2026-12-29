#pragma once

// Model-agnostic extension traits for AtlasInfer's SequenceCore<Instance> innovations.
//
// Model families opt in to Tool-Gap SpecStitch by specializing SpecStitchTraits<Instance> in their
// own *_core.h header instead of adding `if constexpr (std::is_same_v<Instance, ...>)` checks
// inside sequence_core.cpp. Capability concepts (such as kHasDraftTree) likewise dispatch on
// structural executor capabilities rather than concrete family type names.

#include "ninfer/base.h"

#include <string>
#include <string_view>
#include <vector>

namespace ninfer::runtime::atlas {

template <class Instance>
struct SpecStitchTraits {
    static constexpr bool kSupported            = false;
    static constexpr std::string_view kDialect  = "none";

    [[nodiscard]] static std::string build_clean_turn_text(std::string_view) { return {}; }
};

template <class Executor>
inline constexpr bool kHasDraftTree = requires(Executor& executor) {
    { executor.options().draft_tree };
};

} // namespace ninfer::runtime::atlas
