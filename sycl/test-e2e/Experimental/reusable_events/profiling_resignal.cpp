// RUN: %{build} -o %t.out
// RUN: %{run} %t.out

// Test: whether a signal of a reusable event has timestamps is decided for
// each signal, by the queue's enable_profiling or the event's
// enable_profiling{true}, also when the event is signaled again.

#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/experimental/reusable_events.hpp>
#include <sycl/properties/all_properties.hpp>

#include <cassert>
#include <cstdint>
#include <iostream>

namespace syclex = sycl::ext::oneapi::experimental;
using namespace sycl::info;

int Failures = 0;

#define CHECK(Cond)                                                            \
  do {                                                                         \
    if (!(Cond)) {                                                             \
      std::cerr << __LINE__ << ": check failed: " #Cond << std::endl;          \
      ++Failures;                                                              \
    }                                                                          \
  } while (0)

// Signals E on Q behind a kernel, waits for it and checks its timestamps.
// PrevEnd is the command_end of the previous signal with timestamps.
void signalAndCheck(sycl::queue &Q, sycl::event &E, bool ExpectTimestamps,
                    uint64_t &PrevEnd) {
  Q.single_task([]() {});
  syclex::enqueue_signal_event(Q, E);
  E.wait();
  try {
    const uint64_t Submit =
        E.get_profiling_info<event_profiling::command_submit>();
    const uint64_t Start =
        E.get_profiling_info<event_profiling::command_start>();
    const uint64_t End = E.get_profiling_info<event_profiling::command_end>();
    CHECK(ExpectTimestamps);
    CHECK(Start == End);
    CHECK(Submit <= Start);
    CHECK(End != 0);
    CHECK(End >= PrevEnd);
    PrevEnd = End;
  } catch (const sycl::exception &Ex) {
    CHECK(!ExpectTimestamps);
    CHECK(Ex.code() == sycl::errc::invalid);
  }
}

int main() {
  sycl::queue Q;
  sycl::device Dev = Q.get_device();
  sycl::context Ctx = Q.get_context();
  sycl::queue Plain{Ctx, Dev, sycl::property::queue::in_order{}};
  sycl::queue Profiling{Ctx,
                        Dev,
                        {sycl::property::queue::in_order{},
                         sycl::property::queue::enable_profiling{}}};
  uint64_t PrevEnd = 0;

  // An event without properties has timestamps only for signals on a
  // profiling queue, in any order of the queues.
  for (bool LowPower : {false, true}) {
    sycl::event E =
        LowPower
            ? syclex::make_event(Ctx, syclex::properties{syclex::event_mode{
                                          syclex::event_mode_enum::low_power}})
            : syclex::make_event(Ctx);
    signalAndCheck(Profiling, E, true, PrevEnd);
    signalAndCheck(Profiling, E, true, PrevEnd);
    signalAndCheck(Plain, E, false, PrevEnd);
    signalAndCheck(Profiling, E, true, PrevEnd);

    sycl::event F = syclex::make_event(Ctx);
    signalAndCheck(Plain, F, false, PrevEnd);
    signalAndCheck(Profiling, F, true, PrevEnd);
    signalAndCheck(Plain, F, false, PrevEnd);
  }

  // An event created with enable_profiling{true} has timestamps on any queue.
  if (Dev.has(sycl::aspect::ext_oneapi_per_event_profiling)) {
    for (bool LowPower : {false, true}) {
      sycl::event E =
          LowPower
              ? syclex::make_event(
                    Ctx,
                    syclex::properties{
                        syclex::event_mode{syclex::event_mode_enum::low_power},
                        syclex::enable_profiling{true}})
              : syclex::make_event(
                    Ctx, syclex::properties{syclex::enable_profiling{true}});
      signalAndCheck(Plain, E, true, PrevEnd);
      signalAndCheck(Profiling, E, true, PrevEnd);
      signalAndCheck(Plain, E, true, PrevEnd);
    }
  }

  Plain.wait_and_throw();
  Profiling.wait_and_throw();
  if (Failures)
    std::cerr << Failures << " check(s) failed" << std::endl;
  return Failures ? 1 : 0;
}
