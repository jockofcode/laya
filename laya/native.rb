# The C half of the package (laya/native/, built by spin's [[build]] entry
# into liblaya_native.a): matrix / attention kernels for the "native" and
# "accelerate" backends, and the Core ML shim for the "coreml" backend. On a
# platform without Core ML or Accelerate the same symbols exist and report
# themselves unavailable.
module LibLaya
  ffi_func :laya_kernels_version, [], :long
  ffi_func :laya_has_accelerate, [], :long
  # impl 0 portable C, 1 Accelerate; x and y are Array<Float> storage, w a float32 IO::Buffer
  ffi_func :laya_linear, [:long, :float_array, :ptr, :float_array, :long, :long, :long, :long], :long
  ffi_func :laya_attention, [:float_array, :long, :long, :long, :long, :float_array, :float_array, :long, :float_array], :void
  ffi_func :laya_gelu_gate, [:float_array, :long, :long, :float_array], :void

  ffi_func :laya_cml_available, [], :long
  ffi_func :laya_cml_error, [], :str
  # Opening compiles for the Neural Engine (~20-30 s): blocking lets other
  # Spinel threads run meanwhile, so it can load in the background.
  ffi_func :laya_cml_open, [:str, :str, :long], :ptr, blocking: true
  ffi_func :laya_cml_length, [:ptr], :long
  ffi_func :laya_cml_width, [:ptr], :long
  ffi_func :laya_cml_slots, [:ptr], :long
  ffi_func :laya_cml_close, [:ptr], :void
  ffi_func :laya_cml_predict, [:ptr, :ptr, :long, :ptr, :int_array, :long, :long, :ptr], :long
end
