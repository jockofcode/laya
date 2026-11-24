/* The "coreml" backend on platforms without Core ML: reports itself
 * unavailable, so Laya::Agent falls through to the next backend. */
#include <stdint.h>

static const char *laya_cml_msg = "Core ML is only available on macOS";

long laya_cml_available(void) { return 0; }
const char *laya_cml_error(void) { return laya_cml_msg; }
void *laya_cml_open(const char *package, const char *compiled, long units) {
  (void)package; (void)compiled; (void)units;
  return 0;
}
long laya_cml_length(void *h) { (void)h; return 0; }
long laya_cml_width(void *h) { (void)h; return 0; }
long laya_cml_slots(void *h) { (void)h; return 0; }
void laya_cml_close(void *h) { (void)h; }
long laya_cml_predict(void *h, void *emb, long n, void *type, const int64_t *markers, long k,
                      long window, float *out) {
  (void)h; (void)emb; (void)n; (void)type; (void)markers; (void)k; (void)window; (void)out;
  return -1;
}
