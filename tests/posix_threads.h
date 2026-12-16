#ifndef NUMSIM_MATERIALS_TESTS_POSIX_THREADS_H
#define NUMSIM_MATERIALS_TESTS_POSIX_THREADS_H

// pthreads where the platform has them. The test batches hoist every #include line of a
// test file, so a conditional include has to live in a header.
#ifndef _WIN32
#include <pthread.h>
#endif

#endif
