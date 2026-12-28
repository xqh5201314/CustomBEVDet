#pragma once

#include <chrono>

namespace custom_bev {

// Consecutive wall-clock boundaries cover the whole frame. The camera loop
// visits each of read/decode, preprocessing and geometry once per camera.
struct FrameTiming {
    using Clock = std::chrono::steady_clock;
    using Duration = Clock::duration;
    Clock::time_point start = Clock::now(), previous = start;
    Duration readDecode{}, preprocess{}, geometry{}, setup{};
    Duration h2d{}, execute{}, d2h{}, postprocess{};

    void finish(Duration& stage, Clock::time_point now = Clock::now()) {
        stage += now - previous;
        previous = now;
    }

    Duration inference() const { return h2d + execute + d2h; }
    Duration e2e() const { return previous - start; }
};

inline double milliseconds(FrameTiming::Duration elapsed) {
    return std::chrono::duration<double,std::milli>(elapsed).count();
}

} // namespace custom_bev
