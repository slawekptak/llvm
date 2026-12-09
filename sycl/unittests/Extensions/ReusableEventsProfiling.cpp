// Profiling of reusable events is decided for each signal: a signal has
// timestamps if its queue has enable_profiling or the event was created with
// enable_profiling{true}. A backend event created without the profiling flag
// is not signaled again for a signal that needs timestamps.

#include <gtest/gtest.h>
#include <helpers/UrMock.hpp>

#include <detail/event_impl.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>
#include <sycl/ext/oneapi/experimental/reusable_events.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <vector>

namespace syclex = sycl::ext::oneapi::experimental;

namespace {

bool ReusableEventsSupported = true;
std::vector<ur_event_handle_t> CreatedEvents;
std::vector<ur_exp_event_flags_t> CreatedEventFlags;
std::vector<bool> CreatedEventLowPower;
std::vector<ur_event_handle_t> ReleasedEvents;
std::vector<ur_exp_enqueue_ext_flags_t> BarrierFlags;

ur_result_t afterDeviceGetInfo(void *pParams) {
  auto params = *static_cast<ur_device_get_info_params_t *>(pParams);
  ur_bool_t Value = false;
  switch (*params.ppropName) {
  case UR_DEVICE_INFO_REUSABLE_EVENTS_SUPPORT_EXP:
    Value = ReusableEventsSupported;
    break;
  case UR_DEVICE_INFO_PER_EVENT_PROFILING_SUPPORT_EXP:
  case UR_DEVICE_INFO_TIMESTAMP_RECORDING_SUPPORT_EXP:
    Value = true;
    break;
  default:
    return UR_RESULT_SUCCESS;
  }
  if (*params.ppPropValue)
    *static_cast<ur_bool_t *>(*params.ppPropValue) = Value;
  if (*params.ppPropSizeRet)
    **params.ppPropSizeRet = sizeof(ur_bool_t);
  return UR_RESULT_SUCCESS;
}

ur_result_t afterEventCreateExp(void *pParams) {
  auto params = *static_cast<ur_event_create_exp_params_t *>(pParams);
  const ur_exp_event_desc_t *Desc = *params.ppEventDesc;
  bool LowPower = false;
  for (auto *Base = static_cast<const ur_base_desc_t *>(Desc->pNext); Base;
       Base = static_cast<const ur_base_desc_t *>(Base->pNext))
    if (Base->stype == UR_STRUCTURE_TYPE_EXP_EVENT_SYNC_MODE_DESC)
      LowPower =
          reinterpret_cast<const ur_exp_event_sync_mode_desc_t *>(Base)->flags &
          UR_EXP_EVENT_SYNC_MODE_FLAG_LOW_POWER_WAIT;
  CreatedEvents.push_back(**params.pphEvent);
  CreatedEventFlags.push_back(Desc->flags);
  CreatedEventLowPower.push_back(LowPower);
  return UR_RESULT_SUCCESS;
}

ur_result_t beforeEventRelease(void *pParams) {
  auto params = *static_cast<ur_event_release_params_t *>(pParams);
  ReleasedEvents.push_back(*params.phEvent);
  return UR_RESULT_SUCCESS;
}

// A signal of a reusable event passes its backend event in *phEvent; the
// default mock would replace it with a new one.
ur_result_t redefinedBarrierExt(void *pParams) {
  auto params =
      *static_cast<ur_enqueue_events_wait_with_barrier_ext_params_t *>(pParams);
  BarrierFlags.push_back(*params.ppProperties ? (*params.ppProperties)->flags
                                              : 0);
  if (*params.pphEvent && !**params.pphEvent)
    **params.pphEvent = mock::createDummyHandle<ur_event_handle_t>();
  return UR_RESULT_SUCCESS;
}

// Each backend event reports its handle plus the query as its timestamps, so
// that a test can tell whose timestamps it read.
uint64_t profilingValue(ur_event_handle_t Handle, ur_profiling_info_t Info) {
  return reinterpret_cast<std::uintptr_t>(Handle) * 16 +
         static_cast<uint64_t>(Info);
}

ur_result_t redefinedEventGetProfilingInfo(void *pParams) {
  auto params = *static_cast<ur_event_get_profiling_info_params_t *>(pParams);
  if (*params.ppPropValue)
    *static_cast<uint64_t *>(*params.ppPropValue) =
        profilingValue(*params.phEvent, *params.ppropName);
  if (*params.ppPropSizeRet)
    **params.ppPropSizeRet = sizeof(uint64_t);
  return UR_RESULT_SUCCESS;
}

ur_result_t afterEventGetInfo(void *pParams) {
  auto params = *static_cast<ur_event_get_info_params_t *>(pParams);
  if (*params.ppropName == UR_EVENT_INFO_COMMAND_EXECUTION_STATUS &&
      *params.ppPropValue)
    *static_cast<ur_event_status_t *>(*params.ppPropValue) =
        UR_EVENT_STATUS_COMPLETE;
  return UR_RESULT_SUCCESS;
}

uint64_t hostNow() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

ur_event_handle_t handleOf(const sycl::event &E) {
  return sycl::detail::getSyclObjImpl(E)->getHandle();
}

bool wasReleased(ur_event_handle_t Handle) {
  return std::find(ReleasedEvents.begin(), ReleasedEvents.end(), Handle) !=
         ReleasedEvents.end();
}

bool hasTimestamps(const sycl::event &E) {
  try {
    std::ignore =
        E.get_profiling_info<sycl::info::event_profiling::command_end>();
    return true;
  } catch (const sycl::exception &Ex) {
    EXPECT_EQ(Ex.code(), sycl::make_error_code(sycl::errc::invalid));
    return false;
  }
}

// Installs the callbacks before the fixture creates its device and context.
struct Callbacks {
  Callbacks() {
    ReusableEventsSupported = true;
    CreatedEvents.clear();
    CreatedEventFlags.clear();
    CreatedEventLowPower.clear();
    ReleasedEvents.clear();
    BarrierFlags.clear();
    mock::getCallbacks().set_after_callback("urDeviceGetInfo",
                                            &afterDeviceGetInfo);
    mock::getCallbacks().set_after_callback("urEventCreateExp",
                                            &afterEventCreateExp);
    mock::getCallbacks().set_before_callback("urEventRelease",
                                             &beforeEventRelease);
    mock::getCallbacks().set_replace_callback(
        "urEnqueueEventsWaitWithBarrierExt", &redefinedBarrierExt);
    mock::getCallbacks().set_replace_callback("urEventGetProfilingInfo",
                                              &redefinedEventGetProfilingInfo);
    mock::getCallbacks().set_after_callback("urEventGetInfo",
                                            &afterEventGetInfo);
  }
};

class ReusableEventsProfilingTest : public ::testing::Test {
protected:
  sycl::queue plainQueue() {
    return sycl::queue{Ctx, Dev, sycl::property::queue::in_order{}};
  }

  sycl::queue profilingQueue() {
    return sycl::queue{
        Ctx, Dev,
        sycl::property_list{sycl::property::queue::in_order{},
                            sycl::property::queue::enable_profiling{}}};
  }

  sycl::unittest::UrMock<> Mock;
  Callbacks Installed;
  sycl::device Dev;
  sycl::context Ctx{Dev};
};

// The first signal on a profiling queue creates its backend event with the
// profiling flag.
TEST_F(ReusableEventsProfilingTest, FirstSignalOnProfilingQueue) {
  sycl::queue Q = profilingQueue();
  sycl::event E = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(Q, E);
  EXPECT_TRUE(hasTimestamps(E));
  ASSERT_EQ(CreatedEventFlags.size(), 1u);
  EXPECT_TRUE(CreatedEventFlags[0] & UR_EXP_EVENT_FLAG_ENABLE_PROFILING);
  Q.wait();
}

TEST_F(ReusableEventsProfilingTest, NoTimestampsBeforeTheFirstSignal) {
  EXPECT_FALSE(hasTimestamps(syclex::make_event(Ctx)));
  EXPECT_FALSE(hasTimestamps(syclex::make_event(
      Ctx, syclex::properties{syclex::enable_profiling{true}})));
  EXPECT_FALSE(hasTimestamps(sycl::event{}));
}

// A signal on a queue without profiling has no timestamps, whatever an
// earlier signal had. An event created with enable_profiling{true} has them
// on any queue.
TEST_F(ReusableEventsProfilingTest, ProfilingDoesNotCarryOver) {
  sycl::queue Profiling = profilingQueue();
  sycl::queue Plain = plainQueue();
  sycl::event E = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(Profiling, E);
  EXPECT_TRUE(hasTimestamps(E));
  syclex::enqueue_signal_event(Plain, E);
  EXPECT_FALSE(hasTimestamps(E));

  sycl::event P = syclex::make_event(
      Ctx, syclex::properties{syclex::enable_profiling{true}});
  syclex::enqueue_signal_event(Plain, P);
  EXPECT_TRUE(hasTimestamps(P));
  Plain.wait();
  Profiling.wait();
}

// A backend event created without the profiling flag is replaced for a
// signal that needs timestamps, and released. The replacement is kept for a
// later signal that does not need them.
TEST_F(ReusableEventsProfilingTest, BackendEventWithoutTimestampsIsReplaced) {
  sycl::queue Profiling = profilingQueue();
  sycl::queue Plain = plainQueue();
  sycl::event E = syclex::make_event(Ctx);

  syclex::enqueue_signal_event(Plain, E);
  const ur_event_handle_t First = handleOf(E);
  syclex::enqueue_signal_event(Profiling, E);
  const ur_event_handle_t Second = handleOf(E);
  EXPECT_NE(Second, First);
  EXPECT_TRUE(wasReleased(First));
  EXPECT_EQ(E.get_profiling_info<sycl::info::event_profiling::command_end>(),
            profilingValue(Second, UR_PROFILING_INFO_COMMAND_END));
  ASSERT_EQ(CreatedEventFlags.size(), 2u);
  EXPECT_FALSE(CreatedEventFlags[0] & UR_EXP_EVENT_FLAG_ENABLE_PROFILING);
  EXPECT_TRUE(CreatedEventFlags[1] & UR_EXP_EVENT_FLAG_ENABLE_PROFILING);

  syclex::enqueue_signal_event(Plain, E);
  EXPECT_EQ(handleOf(E), Second);
  EXPECT_FALSE(hasTimestamps(E));
  syclex::enqueue_signal_event(Profiling, E);
  EXPECT_EQ(handleOf(E), Second);
  EXPECT_EQ(CreatedEvents.size(), 2u);
  Plain.wait();
  Profiling.wait();
}

// A backend event created for a signal that the backend rejects is released,
// and the event keeps its previous backend event.
TEST_F(ReusableEventsProfilingTest, FailedSignalReleasesTheNewBackendEvent) {
  sycl::queue Profiling = profilingQueue();
  sycl::queue Plain = plainQueue();
  sycl::event E = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(Plain, E);
  const ur_event_handle_t First = handleOf(E);

  mock::getCallbacks().set_replace_callback(
      "urEnqueueEventsWaitWithBarrierExt",
      [](void *) { return UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY; });
  EXPECT_THROW(syclex::enqueue_signal_event(Profiling, E), sycl::exception);
  ASSERT_EQ(CreatedEvents.size(), 2u);
  EXPECT_TRUE(wasReleased(CreatedEvents[1]));
  EXPECT_FALSE(wasReleased(First));
  EXPECT_EQ(handleOf(E), First);
  Plain.wait();
}

// A signal is an empty command, not a profiling tag: command_start is its
// command_end, and command_submit is taken at the call.
TEST_F(ReusableEventsProfilingTest, SignalTimestamps) {
  sycl::queue Plain = plainQueue();
  sycl::queue Profiling = profilingQueue();
  sycl::event E = syclex::make_event(Ctx);
  syclex::enqueue_signal_event(Plain, E);
  EXPECT_FALSE(hasTimestamps(E));

  const uint64_t Before = hostNow();
  syclex::enqueue_signal_event(Profiling, E);
  const uint64_t After = hostNow();
  const uint64_t End =
      profilingValue(handleOf(E), UR_PROFILING_INFO_COMMAND_END);
  EXPECT_EQ(E.get_profiling_info<sycl::info::event_profiling::command_start>(),
            End);
  EXPECT_EQ(E.get_profiling_info<sycl::info::event_profiling::command_end>(),
            End);
  const uint64_t Submit =
      E.get_profiling_info<sycl::info::event_profiling::command_submit>();
  EXPECT_GE(Submit, Before);
  EXPECT_LE(Submit, After);
  Plain.wait();
  Profiling.wait();
}

// A profiling tag affects only the signal it produces.
TEST_F(ReusableEventsProfilingTest, ProfilingTagAffectsOnlyItsSignal) {
  sycl::queue Plain = plainQueue();
  sycl::event Tag = syclex::submit_profiling_tag(Plain);
  EXPECT_TRUE(hasTimestamps(Tag));
  Plain.wait();
  syclex::enqueue_signal_event(Plain, Tag);
  EXPECT_FALSE(hasTimestamps(Tag));
  Plain.wait();
}

// The event mode of make_event applies to every backend event created for
// the event, including the replacement for a signal that needs timestamps.
TEST_F(ReusableEventsProfilingTest, MadeEventKeepsItsMode) {
  sycl::queue Plain = plainQueue();
  sycl::queue Profiling = profilingQueue();
  sycl::event E =
      syclex::make_event(Ctx, syclex::properties{syclex::event_mode{
                                  syclex::event_mode_enum::low_power}});
  syclex::enqueue_signal_event(Plain, E);
  syclex::enqueue_signal_event(Profiling, E);
  ASSERT_EQ(CreatedEventLowPower.size(), 2u);
  EXPECT_TRUE(CreatedEventLowPower[0]);
  EXPECT_TRUE(CreatedEventLowPower[1]);
  Plain.wait();
  Profiling.wait();
}

// The event mode of submit_with_event is kept by the event: a backend event
// created for a later signal of it uses the mode.
TEST_F(ReusableEventsProfilingTest, SubmittedEventKeepsItsMode) {
  sycl::queue Q{Ctx, Dev};
  sycl::queue Profiling = profilingQueue();
  sycl::event E = syclex::submit_with_event(
      Q,
      syclex::properties{
          syclex::event_mode{syclex::event_mode_enum::low_power}},
      [&](sycl::handler &CGH) { syclex::barrier(CGH); });
  Q.wait();
  // The backend event of the barrier has no timestamps: the signal on the
  // profiling queue creates a new one.
  syclex::enqueue_signal_event(Profiling, E);
  ASSERT_EQ(CreatedEventLowPower.size(), 1u);
  EXPECT_TRUE(CreatedEventLowPower[0]);
  Profiling.wait();
}

// Without reusable events the barrier of each signal creates the backend
// event, with the mode of the event.
TEST_F(ReusableEventsProfilingTest, FallbackSignalKeepsTheMode) {
  ReusableEventsSupported = false;
  sycl::context NoReuseCtx{Dev};
  sycl::queue Q{NoReuseCtx, Dev, sycl::property::queue::in_order{}};
  sycl::event E =
      syclex::make_event(NoReuseCtx, syclex::properties{syclex::event_mode{
                                         syclex::event_mode_enum::low_power}});
  syclex::enqueue_signal_event(Q, E);
  syclex::enqueue_signal_event(Q, E);
  ASSERT_EQ(BarrierFlags.size(), 2u);
  for (ur_exp_enqueue_ext_flags_t Flags : BarrierFlags)
    EXPECT_TRUE(Flags & UR_EXP_ENQUEUE_EXT_FLAG_LOW_POWER_EVENTS_SUPPORT);
  Q.wait();
}

} // namespace
