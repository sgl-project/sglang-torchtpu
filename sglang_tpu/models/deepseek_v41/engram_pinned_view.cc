// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Compatibility shim for the pinned TorchTPU wheel used by the v12 recipe.
#include <cstdint>
#include <dlfcn.h>

namespace {
struct StatusOrStorage {
  uint64_t rep = 0;
  void *value = nullptr;
  uint64_t pad[6]{};
};

void *LookupSymbol(void *primary, void *fallback, const char *name) {
  if (primary) {
    if (void *sym = dlsym(primary, name))
      return sym;
  }
  return fallback ? dlsym(fallback, name) : nullptr;
}

}  // namespace

extern "C" uintptr_t ExtractPinnedHostPtr(void *py_tensor_obj,
                                          const char *common_so_path,
                                          const char *xla_so_path,
                                          void **external_ref) {
  if (!external_ref || !py_tensor_obj || !common_so_path || !common_so_path[0])
    return 0;

  void *common_lib =
      dlopen(common_so_path, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
  if (!common_lib) {
    common_lib = dlopen(common_so_path, RTLD_NOW | RTLD_LOCAL);
  }
  if (!common_lib)
    return 0;

  void *xla_lib = nullptr;
  if (xla_so_path && xla_so_path[0]) {
    xla_lib = dlopen(xla_so_path, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (!xla_lib) {
      xla_lib = dlopen(xla_so_path, RTLD_NOW | RTLD_LOCAL);
    }
  }

  using GetBaseTensorBufferFn = void (*)(void *, const void *);
  using AwaitBufferFn = void (*)(void *, void *);
  using DestroyHandleFn = void (*)(void *);
  using AcquireExternalRefFn = void (*)(void *, void *);

  auto get_base = reinterpret_cast<GetBaseTensorBufferFn>(
      LookupSymbol(common_lib, xla_lib,
                   "_ZN9torch_tpu19GetBaseTensorBufferERKN2at6TensorE"));
  auto await_buf = reinterpret_cast<AwaitBufferFn>(LookupSymbol(
      common_lib, xla_lib, "_ZN9torch_tpu18TensorBufferHandle11AwaitBufferEv"));
  auto destroy_handle = reinterpret_cast<DestroyHandleFn>(LookupSymbol(
      common_lib, xla_lib, "_ZN9torch_tpu18TensorBufferHandleD1Ev"));
  auto acquire_ref = reinterpret_cast<AcquireExternalRefFn>(
      LookupSymbol(xla_lib, common_lib,
                   "_ZN3xla14PjRtCApiBuffer24AcquireExternalReferenceEv"));
  if (!get_base || !await_buf || !destroy_handle || !acquire_ref)
    return 0;

  // CPython 64-bit THPVariable layout: PyObject_HEAD (2 pointers) + at::Tensor.
  const void *at_tensor =
      reinterpret_cast<const char *>(py_tensor_obj) + 2 * sizeof(void *);

  StatusOrStorage handle_so;
  get_base(&handle_so, at_tensor);
  if (handle_so.rep != 1)
    return 0;

  StatusOrStorage buf_so;
  await_buf(&buf_so, &handle_so.value);
  if (buf_so.rep != 1 || !buf_so.value) {
    destroy_handle(&handle_so.value);
    return 0;
  }

  StatusOrStorage ref_so;
  acquire_ref(&ref_so, buf_so.value);
  uintptr_t ptr = 0;
  if (ref_so.rep == 1 && ref_so.value) {
    // PjRtCApiExternalReference: offset 0 = vtable, offset 8 = void* data_ptr_.
    ptr = reinterpret_cast<const uintptr_t *>(ref_so.value)[1];
    *external_ref = ref_so.value;
  }
  destroy_handle(&handle_so.value);
  return ptr;
}


extern "C" void ReleasePinnedHostRef(void *ref) {
  if (!ref) return;
  auto vtable = *reinterpret_cast<void ***>(ref);
  reinterpret_cast<void (*)(void *)>(vtable[1])(ref);
}
