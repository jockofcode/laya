/*
 * Laya's "coreml" backend: runs laya-coreml's ANE bundle
 * (aac6fef/laya-multilingual-coreml-ane, model.mlpackage) through Core ML,
 * on the Neural Engine by default. Spinel does everything around it:
 * tokenizer, prompt, embedding lookup, the act head and calibration, exactly
 * as laya_coreml/ane.py does around coremltools.
 *
 * The package's signature (fixed shapes, float16):
 *   embeddings   [1, W, 1, L]   token embeddings, channel-major
 *   full_mask    [1, L, 1, L]   [key, query]: 0 attend, -1e4 masked
 *   local_mask   [1, L, 1, L]   same, sliding window
 *   type_vectors [1, W, 1, 1]   question-type embedding
 *   marker_map   [1, L, 1, S]   one-hot position of each option marker
 * and two outputs told apart by shape: [1, 1, 1, S] option logits and
 * [1, W, 1, 1] pooled CLS state.
 */
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define HALF_ZERO 0x0000
#define HALF_ONE 0x3C00
#define HALF_MASKED 0xF0E2 /* -10000.0 */

static char laya_cml_err[2048];

static void set_err(NSString *what, NSError *e) {
  NSString *s = e ? [NSString stringWithFormat:@"%@: %@", what, e.localizedDescription] : what;
  strlcpy(laya_cml_err, s.UTF8String ? s.UTF8String : "unknown Core ML error", sizeof laya_cml_err);
}

@interface LayaCML : NSObject
@property(strong) MLModel *model;
@property(copy) NSString *logitsName;
@property(copy) NSString *pooledName;
@property long length, width, slots;
@end
@implementation LayaCML
@end

long laya_cml_available(void) { return 1; }

const char *laya_cml_error(void) { return laya_cml_err; }

static float half_to_float(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x3ff, bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((mant & 0x400) == 0) {
        mant <<= 1;
        exp--;
      }
      bits = sign | (exp << 23) | ((mant & 0x3ff) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000 | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  memcpy(&f, &bits, sizeof f);
  return f;
}

/* Element `flat` of `a` in logical (row-major over its shape) order. */
static float element(MLMultiArray *a, long flat) {
  NSArray<NSNumber *> *shape = a.shape, *strides = a.strides;
  long off = 0;
  for (long d = (long)shape.count - 1; d >= 0; d--) {
    long size = shape[d].longValue;
    off += (flat % size) * strides[d].longValue;
    flat /= size;
  }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  const void *p = a.dataPointer;
#pragma clang diagnostic pop
  switch (a.dataType) {
    case MLMultiArrayDataTypeFloat16: return half_to_float(((const uint16_t *)p)[off]);
    case MLMultiArrayDataTypeFloat32: return ((const float *)p)[off];
    case MLMultiArrayDataTypeDouble: return (float)((const double *)p)[off];
    default: return [a[off] floatValue];
  }
}

static NSArray<NSNumber *> *shape_of(MLModelDescription *d, NSString *name, BOOL input) {
  MLFeatureDescription *f = input ? d.inputDescriptionsByName[name] : d.outputDescriptionsByName[name];
  return f.multiArrayConstraint.shape;
}

/*
 * units: 0 CPU + Neural Engine (default, the validated configuration),
 *        1 all, 2 CPU only, 3 CPU + GPU.
 * `compiled` is where the compiled .mlmodelc is cached; it is built from
 * `package` on first use (that first load takes a while).
 */
void *laya_cml_open(const char *package, const char *compiled, long units) {
  @autoreleasepool {
    laya_cml_err[0] = 0;
    NSFileManager *fm = NSFileManager.defaultManager;
    NSString *pkg = @(package), *cpath = @(compiled);
    NSError *e = nil;
    NSURL *curl = [NSURL fileURLWithPath:cpath];
    if (![fm fileExistsAtPath:cpath]) {
      if (![fm fileExistsAtPath:pkg]) {
        set_err([NSString stringWithFormat:@"no Core ML package at %@", pkg], nil);
        return NULL;
      }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      NSURL *tmp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:pkg] error:&e];
#pragma clang diagnostic pop
      if (!tmp) {
        set_err(@"compiling the Core ML package failed", e);
        return NULL;
      }
      if (![fm moveItemAtURL:tmp toURL:curl error:nil]) curl = tmp; /* uncached, still usable */
    }
    MLModelConfiguration *cfg = [MLModelConfiguration new];
    switch (units) {
      case 1: cfg.computeUnits = MLComputeUnitsAll; break;
      case 2: cfg.computeUnits = MLComputeUnitsCPUOnly; break;
      case 3: cfg.computeUnits = MLComputeUnitsCPUAndGPU; break;
      default:
        if (@available(macOS 13.0, *)) cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        else cfg.computeUnits = MLComputeUnitsAll;
    }
    MLModel *m = [MLModel modelWithContentsOfURL:curl configuration:cfg error:&e];
    if (!m) {
      set_err(@"loading the Core ML model failed", e);
      return NULL;
    }
    MLModelDescription *d = m.modelDescription;
    NSArray<NSNumber *> *emb = shape_of(d, @"embeddings", YES), *map = shape_of(d, @"marker_map", YES);
    if (emb.count != 4 || map.count != 4 || !shape_of(d, @"full_mask", YES) ||
        !shape_of(d, @"local_mask", YES) || !shape_of(d, @"type_vectors", YES)) {
      set_err(@"Core ML package does not have the laya-coreml-ane signature", nil);
      return NULL;
    }
    LayaCML *h = [LayaCML new];
    h.model = m;
    h.width = emb[1].longValue;
    h.length = emb[3].longValue;
    h.slots = map[3].longValue;
    for (NSString *name in d.outputDescriptionsByName) {
      NSArray<NSNumber *> *s = shape_of(d, name, NO);
      if (s.count >= 2 && s[1].longValue == 1) h.logitsName = name;
      else h.pooledName = name;
    }
    if (!h.logitsName || !h.pooledName) {
      set_err(@"Core ML package outputs are not (logits, pooled)", nil);
      return NULL;
    }
    return (__bridge_retained void *)h;
  }
}

long laya_cml_length(void *handle) { return ((__bridge LayaCML *)handle).length; }
long laya_cml_width(void *handle) { return ((__bridge LayaCML *)handle).width; }
long laya_cml_slots(void *handle) { return ((__bridge LayaCML *)handle).slots; }

void laya_cml_close(void *handle) {
  if (handle) CFBridgingRelease(handle);
}

static MLMultiArray *f16(void *data, long a, long b, long c, long d, NSError **e) {
  return [[MLMultiArray alloc] initWithDataPointer:data
                                             shape:@[ @(a), @(b), @(c), @(d) ]
                                          dataType:MLMultiArrayDataTypeFloat16
                                           strides:@[ @(b * c * d), @(c * d), @(d), @1 ]
                                       deallocator:nil
                                             error:e];
}

/* The prediction proper; inputs are already laid out. */
static long run(LayaCML *h, void *emb, uint16_t *full, uint16_t *local, void *type, uint16_t *map,
                float *out) {
  long L = h.length, W = h.width, S = h.slots;
  NSError *e = nil;
  MLMultiArray *a_emb = f16(emb, 1, W, 1, L, &e), *a_full = f16(full, 1, L, 1, L, &e),
               *a_local = f16(local, 1, L, 1, L, &e), *a_type = f16(type, 1, W, 1, 1, &e),
               *a_map = f16(map, 1, L, 1, S, &e);
  if (!a_emb || !a_full || !a_local || !a_type || !a_map) {
    set_err(@"building Core ML inputs failed", e);
    return -1;
  }
  MLDictionaryFeatureProvider *in = [[MLDictionaryFeatureProvider alloc]
      initWithDictionary:@{
        @"embeddings" : a_emb,
        @"full_mask" : a_full,
        @"local_mask" : a_local,
        @"type_vectors" : a_type,
        @"marker_map" : a_map
      }
                   error:&e];
  id<MLFeatureProvider> res = in ? [h.model predictionFromFeatures:in error:&e] : nil;
  if (!res) {
    set_err(@"Core ML prediction failed", e);
    return -1;
  }
  MLMultiArray *lg = [res featureValueForName:h.logitsName].multiArrayValue;
  MLMultiArray *po = [res featureValueForName:h.pooledName].multiArrayValue;
  if (!lg || !po || lg.count < S || po.count < W) {
    set_err(@"Core ML outputs have unexpected shapes", nil);
    return -1;
  }
  for (long i = 0; i < S; i++) out[i] = element(lg, i);
  for (long i = 0; i < W; i++) out[S + i] = element(po, i);
  return 0;
}

/*
 * emb:  W x L float16 bits, channel-major (row c holds channel c of every position)
 * n:    valid tokens (positions n..L-1 are padding)
 * type: W float16 bits
 * markers: k option marker positions
 * window: sliding-attention half width (local_attention / 2)
 * out:  float32, S option logits then W pooled values
 * Returns 0, or -1 with laya_cml_error() set.
 */
long laya_cml_predict(void *handle, void *emb, long n, void *type, const int64_t *markers, long k,
                      long window, float *out) {
  LayaCML *h = (__bridge LayaCML *)handle;
  long L = h.length, W = h.width, S = h.slots;
  if (n < 1 || n > L || k < 0 || k > S) {
    set_err(@"sequence does not fit the Core ML package's fixed shape", nil);
    return -1;
  }
  uint16_t *full = malloc(sizeof(uint16_t) * (size_t)(L * L));
  uint16_t *local = malloc(sizeof(uint16_t) * (size_t)(L * L));
  uint16_t *map = calloc((size_t)(L * S), sizeof(uint16_t));
  long rc = -1;
  if (!full || !local || !map) {
    set_err(@"out of memory", nil);
    goto done;
  }
  for (long key = 0; key < L; key++)
    for (long q = 0; q < L; q++) {
      long dist = key > q ? key - q : q - key;
      int valid_key = key < n, valid_q = q < n;
      full[key * L + q] = valid_key ? HALF_ZERO : HALF_MASKED;
      local[key * L + q] = (valid_key && (dist <= window || !valid_q)) ? HALF_ZERO : HALF_MASKED;
    }
  for (long s = 0; s < S; s++) {
    long pos = s < k ? (long)markers[s] : 0;
    if (pos < 0 || pos >= L) {
      set_err(@"marker position outside the sequence", nil);
      goto done;
    }
    map[pos * S + s] = HALF_ONE;
  }
  @autoreleasepool {
    rc = run(h, emb, full, local, type, map, out);
  }
done:
  free(full);
  free(local);
  free(map);
  return rc;
}
