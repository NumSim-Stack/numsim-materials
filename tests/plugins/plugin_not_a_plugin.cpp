// A shared library without the plugin entry points.
#if defined(_WIN32)
#define NUMSIM_TEST_EXPORT __declspec(dllexport)
#else
#define NUMSIM_TEST_EXPORT __attribute__((visibility("default")))
#endif

extern "C" NUMSIM_TEST_EXPORT int numsim_test_unrelated() { return 7; }
