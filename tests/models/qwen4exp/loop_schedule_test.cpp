#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    using namespace basalt::kernels;

    loop_adapter_free();
    assert(!loop_adapter().loaded());
    assert(loop_extra_gdn_slots(0, 48, 4) == 0);
    assert(loop_extra_qsa_slots(0, 48, 4) == 0);

    const std::vector<LoopStep> base = build_loop_schedule(48, 4, 0, 48);
    assert(base.size() == 48);
    int64_t exp_g = 0, exp_q = 0;
    for (int64_t l = 0; l < 48; ++l) {
        const LoopStep& s = base[(size_t) l];
        assert(s.layer == l);
        assert(s.pass == 0);
        if ((l % 4) == 3) {
            assert(s.qsa_slot == exp_q++);
            assert(s.gdn_slot == -1);
        } else {
            assert(s.gdn_slot == exp_g++);
            assert(s.qsa_slot == -1);
        }
        assert(s.pending_before == (l > 0));
        assert(s.materialize_after == (l == 47));
    }
    assert(exp_g == 36);
    assert(exp_q == 12);

    const std::vector<LoopStep> split = build_loop_schedule(48, 4, 16, 32);
    assert(split.size() == 16);
    assert(split.front().layer == 16 && !split.front().pending_before);
    assert(split.back().layer == 31 && split.back().materialize_after);

    std::puts("qwen4exp_loop_schedule_test: ok");
    return 0;
}
