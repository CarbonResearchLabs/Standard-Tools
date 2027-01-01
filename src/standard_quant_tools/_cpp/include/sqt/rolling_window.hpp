#pragma once

#include <cstddef>

namespace sqt::detail {

// Shifted rolling moments require a complete window and a reference bar
// inside it. The caller pre-fills outputs with NaN. Only test the incoming
// bar, and rebuild on the first full window after each gap. This skips all
// arithmetic on missing data, including attempts to subtract infinities.
// Rebuild every width slides to keep the reference current, or sooner
// when slide reports a loss of precision after a finite outlier leaves.
template <class Valid, class Rebuild, class Slide, class Write>
inline void complete_windows(std::size_t n, std::size_t width, Valid valid,
                             Rebuild rebuild, Slide slide, Write write) {
    std::size_t consecutive = 0, slides = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!valid(i)) {
            consecutive = 0;
            continue;
        }
        if (++consecutive < width) continue;
        if (consecutive == width || ++slides == width || slide(i - width, i)) {
            rebuild(i + 1 - width);
            slides = 0;
        }
        write(i);
    }
}

}  // namespace sqt::detail
