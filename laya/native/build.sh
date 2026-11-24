#!/bin/sh
# Builds liblaya_native.a (the "native", "accelerate" and "coreml" backends)
# and the system link inputs they need. Run by spin's [[build]] entry.
#
# spin.toml's [native] libs is one flat list with no per-platform switch, so,
# as in the sdl package, this always produces the same artifact names:
# the real thing for the host OS, and a harmless placeholder (an archive
# holding one empty object, which every linker accepts and ignores) for the
# rest.
#
#   macOS: kernels with Accelerate, the Objective-C Core ML shim, and the SDK's
#          CoreML / Foundation / Accelerate / libobjc stubs; laya_system.ld empty
#   other: portable kernels, the Core ML stub, placeholder .tbd files, and
#          laya_system.ld, a GNU ld script linking pthread and libm
set -e
CC="${CC:-cc}"
CFLAGS="${LAYA_CFLAGS:--O3}"

rm -f ./*.o liblaya_native.a
$CC -c -x c /dev/null -o empty.o
ar rcs empty.a empty.o

if [ "$(uname)" = "Darwin" ]; then
  SDK="$(xcrun --sdk macosx --show-sdk-path 2>/dev/null || true)"
  [ -n "$SDK" ] || SDK="/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
  $CC $CFLAGS -DLAYA_ACCELERATE -c laya_kernels.c -o laya_kernels.o
  $CC $CFLAGS -fobjc-arc -c laya_coreml.m -o laya_coreml.o
  for f in CoreML Foundation Accelerate; do
    cp "$SDK/System/Library/Frameworks/$f.framework/$f.tbd" "$f.tbd"
  done
  cp "$SDK/usr/lib/libobjc.tbd" libobjc.tbd
  cp empty.a laya_system.ld
else
  $CC $CFLAGS -fPIC -c laya_kernels.c -o laya_kernels.o
  $CC $CFLAGS -fPIC -c laya_coreml_stub.c -o laya_coreml.o
  for f in CoreML Foundation Accelerate libobjc; do
    cp empty.a "$f.tbd"
  done
  printf 'GROUP ( -lpthread -lm )\n' > laya_system.ld
fi
ar rcs liblaya_native.a laya_kernels.o laya_coreml.o
