#pragma once
#include <stdint.h>

// C bridge solely between two translation units. No guessed CANN declarations.
extern "C" {
struct LN206;
int32_t prepare206(void *x, void *w, void *b, void *out, int64_t rows,LN206 **pending, uint64_t *workspace);
int32_t issue206(LN206 *, void *workspace, void *stream);
void release206(LN206 *);
}

