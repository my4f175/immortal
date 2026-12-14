// Zero-nvcc CUDA C++ runtime compiler (NVRTC) & ultra-low-latency PyTorch kernel launcher.
// Compiles with plain g++ + pybind11 + torch headers + -ldl (no CUDA SDK headers required).

#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

// ---- Minimal NVRTC ABI declarations ----
typedef int nvrtcResult;
typedef void* nvrtcProgram;

typedef nvrtcResult (*fn_nvrtcVersion)(int*, int*);
typedef const char* (*fn_nvrtcGetErrorString)(nvrtcResult);
typedef nvrtcResult (*fn_nvrtcCreateProgram)(
    nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
typedef nvrtcResult (*fn_nvrtcDestroyProgram)(nvrtcProgram*);
typedef nvrtcResult (*fn_nvrtcCompileProgram)(nvrtcProgram, int, const char* const*);
typedef nvrtcResult (*fn_nvrtcGetProgramLogSize)(nvrtcProgram, size_t*);
typedef nvrtcResult (*fn_nvrtcGetProgramLog)(nvrtcProgram, char*);
typedef nvrtcResult (*fn_nvrtcGetCUBINSize)(nvrtcProgram, size_t*);
typedef nvrtcResult (*fn_nvrtcGetCUBIN)(nvrtcProgram, char*);
typedef nvrtcResult (*fn_nvrtcGetPTXSize)(nvrtcProgram, size_t*);
typedef nvrtcResult (*fn_nvrtcGetPTX)(nvrtcProgram, char*);

// ---- Minimal CUDA Driver ABI declarations ----
typedef int CUresult;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;

typedef CUresult (*fn_cuGetErrorString)(CUresult, const char**);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule*, const void*);
typedef CUresult (*fn_cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**);
typedef CUresult (*fn_cuModuleUnload)(CUmodule);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    CUstream hStream,
    void** kernelParams,
    void** extra);

struct CudaApis {
    void* nvrtc_lib = nullptr;
    void* cuda_lib = nullptr;

    fn_nvrtcVersion nvrtcVersion = nullptr;
    fn_nvrtcGetErrorString nvrtcGetErrorString = nullptr;
    fn_nvrtcCreateProgram nvrtcCreateProgram = nullptr;
    fn_nvrtcDestroyProgram nvrtcDestroyProgram = nullptr;
    fn_nvrtcCompileProgram nvrtcCompileProgram = nullptr;
    fn_nvrtcGetProgramLogSize nvrtcGetProgramLogSize = nullptr;
    fn_nvrtcGetProgramLog nvrtcGetProgramLog = nullptr;
    fn_nvrtcGetCUBINSize nvrtcGetCUBINSize = nullptr;
    fn_nvrtcGetCUBIN nvrtcGetCUBIN = nullptr;
    fn_nvrtcGetPTXSize nvrtcGetPTXSize = nullptr;
    fn_nvrtcGetPTX nvrtcGetPTX = nullptr;

    fn_cuGetErrorString cuGetErrorString = nullptr;
    fn_cuModuleLoadData cuModuleLoadData = nullptr;
    fn_cuModuleUnload cuModuleUnload = nullptr;
    fn_cuModuleGetFunction cuModuleGetFunction = nullptr;
    fn_cuLaunchKernel cuLaunchKernel = nullptr;

    template <typename T>
    static T load_sym(void* lib, const char* name) {
        void* sym = dlsym(lib, name);
        if (!sym) {
            throw std::runtime_error(std::string("Failed to load symbol: ") + name);
        }
        return reinterpret_cast<T>(sym);
    }

    static CudaApis& get() {
        static CudaApis apis;
        return apis;
    }

private:
    CudaApis() {
        const char* nvrtc_names[] = {"libnvrtc.so.12", "libnvrtc.so", nullptr};
        for (int i = 0; nvrtc_names[i]; ++i) {
            nvrtc_lib = dlopen(nvrtc_names[i], RTLD_NOW | RTLD_GLOBAL);
            if (nvrtc_lib) break;
        }
        if (!nvrtc_lib) {
            throw std::runtime_error(std::string("Failed to dlopen libnvrtc: ") + dlerror());
        }
        const char* cuda_names[] = {"libcuda.so.1", "libcuda.so", nullptr};
        for (int i = 0; cuda_names[i]; ++i) {
            cuda_lib = dlopen(cuda_names[i], RTLD_NOW | RTLD_GLOBAL);
            if (cuda_lib) break;
        }
        if (!cuda_lib) {
            throw std::runtime_error(std::string("Failed to dlopen libcuda: ") + dlerror());
        }

        nvrtcVersion = load_sym<fn_nvrtcVersion>(nvrtc_lib, "nvrtcVersion");
        nvrtcGetErrorString = load_sym<fn_nvrtcGetErrorString>(nvrtc_lib, "nvrtcGetErrorString");
        nvrtcCreateProgram = load_sym<fn_nvrtcCreateProgram>(nvrtc_lib, "nvrtcCreateProgram");
        nvrtcDestroyProgram = load_sym<fn_nvrtcDestroyProgram>(nvrtc_lib, "nvrtcDestroyProgram");
        nvrtcCompileProgram = load_sym<fn_nvrtcCompileProgram>(nvrtc_lib, "nvrtcCompileProgram");
        nvrtcGetProgramLogSize = load_sym<fn_nvrtcGetProgramLogSize>(nvrtc_lib, "nvrtcGetProgramLogSize");
        nvrtcGetProgramLog = load_sym<fn_nvrtcGetProgramLog>(nvrtc_lib, "nvrtcGetProgramLog");
        nvrtcGetCUBINSize = load_sym<fn_nvrtcGetCUBINSize>(nvrtc_lib, "nvrtcGetCUBINSize");
        nvrtcGetCUBIN = load_sym<fn_nvrtcGetCUBIN>(nvrtc_lib, "nvrtcGetCUBIN");
        nvrtcGetPTXSize = load_sym<fn_nvrtcGetPTXSize>(nvrtc_lib, "nvrtcGetPTXSize");
        nvrtcGetPTX = load_sym<fn_nvrtcGetPTX>(nvrtc_lib, "nvrtcGetPTX");

        cuGetErrorString = load_sym<fn_cuGetErrorString>(cuda_lib, "cuGetErrorString");
        cuModuleLoadData = load_sym<fn_cuModuleLoadData>(cuda_lib, "cuModuleLoadData");
        cuModuleUnload = load_sym<fn_cuModuleUnload>(cuda_lib, "cuModuleUnload");
        cuModuleGetFunction = load_sym<fn_cuModuleGetFunction>(cuda_lib, "cuModuleGetFunction");
        cuLaunchKernel = load_sym<fn_cuLaunchKernel>(cuda_lib, "cuLaunchKernel");
    }
};

static void check_cu(CUresult err, const char* ctx) {
    if (err != 0) {
        const char* msg = "unknown";
        CudaApis::get().cuGetErrorString(err, &msg);
        throw std::runtime_error(std::string(ctx) + " failed (CUresult=" + std::to_string(err) + "): " + msg);
    }
}

py::tuple nvrtc_version() {
    auto& api = CudaApis::get();
    int maj = 0, min = 0;
    api.nvrtcVersion(&maj, &min);
    return py::make_tuple(maj, min);
}

py::bytes compile_cu(
    const std::string& source,
    const std::string& name,
    const std::vector<std::string>& options,
    const std::vector<std::string>& header_names,
    const std::vector<std::string>& header_sources,
    bool emit_cubin) {
    auto& api = CudaApis::get();
    if (header_names.size() != header_sources.size()) {
        throw std::invalid_argument("header_names and header_sources size mismatch");
    }
    std::vector<const char*> h_names, h_srcs;
    h_names.reserve(header_names.size());
    h_srcs.reserve(header_sources.size());
    for (size_t i = 0; i < header_names.size(); ++i) {
        h_names.push_back(header_names[i].c_str());
        h_srcs.push_back(header_sources[i].c_str());
    }

    nvrtcProgram prog = nullptr;
    nvrtcResult res = api.nvrtcCreateProgram(
        &prog, source.c_str(), name.c_str(),
        static_cast<int>(h_names.size()),
        h_srcs.empty() ? nullptr : h_srcs.data(),
        h_names.empty() ? nullptr : h_names.data());
    if (res != 0) {
        throw std::runtime_error(std::string("nvrtcCreateProgram failed: ") + api.nvrtcGetErrorString(res));
    }

    std::vector<const char*> c_opts;
    c_opts.reserve(options.size());
    for (const auto& s : options) c_opts.push_back(s.c_str());

    nvrtcResult comp = api.nvrtcCompileProgram(prog, static_cast<int>(c_opts.size()), c_opts.data());
    size_t log_sz = 0;
    api.nvrtcGetProgramLogSize(prog, &log_sz);
    std::string log(log_sz, '\0');
    if (log_sz > 1) {
        api.nvrtcGetProgramLog(prog, log.data());
    }
    if (comp != 0) {
        api.nvrtcDestroyProgram(&prog);
        throw std::runtime_error(
            std::string("NVRTC compile failed (") + api.nvrtcGetErrorString(comp) + "):\n" + log);
    }

    std::string out;
    if (emit_cubin) {
        size_t sz = 0;
        res = api.nvrtcGetCUBINSize(prog, &sz);
        if (res != 0 || sz == 0) {
            api.nvrtcDestroyProgram(&prog);
            throw std::runtime_error("nvrtcGetCUBINSize failed (make sure --gpu-architecture=sm_XX is passed)");
        }
        out.resize(sz);
        res = api.nvrtcGetCUBIN(prog, out.data());
        if (res != 0) {
            api.nvrtcDestroyProgram(&prog);
            throw std::runtime_error("nvrtcGetCUBIN failed");
        }
    } else {
        size_t sz = 0;
        res = api.nvrtcGetPTXSize(prog, &sz);
        if (res != 0) {
            api.nvrtcDestroyProgram(&prog);
            throw std::runtime_error("nvrtcGetPTXSize failed");
        }
        out.resize(sz);
        res = api.nvrtcGetPTX(prog, out.data());
        if (res != 0) {
            api.nvrtcDestroyProgram(&prog);
            throw std::runtime_error("nvrtcGetPTX failed");
        }
    }
    api.nvrtcDestroyProgram(&prog);
    return py::bytes(out);
}

uintptr_t load_module(const py::bytes& binary) {
    // Ensure PyTorch CUDA context is initialized before loading module
    if (!torch::cuda::is_available()) {
        throw std::runtime_error("CUDA is not available");
    }
    (void)torch::empty({1}, torch::TensorOptions().device(torch::kCUDA));
    char* buf = nullptr;
    py::ssize_t len = 0;
    if (PYBIND11_BYTES_AS_STRING_AND_SIZE(binary.ptr(), &buf, &len) != 0) {
        throw std::runtime_error("Failed to read binary bytes");
    }
    CUmodule mod = nullptr;
    check_cu(CudaApis::get().cuModuleLoadData(&mod, buf), "cuModuleLoadData");
    return reinterpret_cast<uintptr_t>(mod);
}

void unload_module(uintptr_t mod_handle) {
    if (mod_handle != 0) {
        check_cu(CudaApis::get().cuModuleUnload(reinterpret_cast<CUmodule>(mod_handle)), "cuModuleUnload");
    }
}

uintptr_t get_function(uintptr_t mod_handle, const std::string& func_name) {
    CUfunction fn = nullptr;
    check_cu(
        CudaApis::get().cuModuleGetFunction(&fn, reinterpret_cast<CUmodule>(mod_handle), func_name.c_str()),
        ("cuModuleGetFunction(" + func_name + ")").c_str());
    return reinterpret_cast<uintptr_t>(fn);
}

// Fast generic kernel launcher accepting PyTorch CUDA tensors, int32/int64, float32.
// Spec string characters:
//   'p' : torch.Tensor -> void* data_ptr() (passed as uint64_t pointer)
//   'i' : int32_t
//   'I' : uint32_t
//   'q' : int64_t
//   'Q' : uint64_t
//   'f' : float
void launch(
    uintptr_t func_handle,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t bx, uint32_t by, uint32_t bz,
    uint32_t shared_mem,
    uintptr_t stream_handle,
    const std::string& arg_spec,
    const py::tuple& args) {
    const size_t n = arg_spec.size();
    if (static_cast<size_t>(args.size()) != n) {
        throw std::invalid_argument("arg_spec length != args length");
    }
    if (n > 64) {
        throw std::invalid_argument("Too many kernel args (>64)");
    }

    alignas(8) uint64_t storage[64];
    void* params[64];

    for (size_t i = 0; i < n; ++i) {
        char c = arg_spec[i];
        py::handle obj = args[i];
        if (c == 'p') {
            torch::Tensor t = py::cast<torch::Tensor>(obj);
            uint64_t ptr = reinterpret_cast<uint64_t>(t.data_ptr());
            storage[i] = ptr;
            params[i] = &storage[i];
        } else if (c == 'i') {
            int32_t v = py::cast<int32_t>(obj);
            std::memcpy(&storage[i], &v, sizeof(v));
            params[i] = &storage[i];
        } else if (c == 'I') {
            uint32_t v = py::cast<uint32_t>(obj);
            std::memcpy(&storage[i], &v, sizeof(v));
            params[i] = &storage[i];
        } else if (c == 'q') {
            int64_t v = py::cast<int64_t>(obj);
            std::memcpy(&storage[i], &v, sizeof(v));
            params[i] = &storage[i];
        } else if (c == 'Q') {
            uint64_t v = py::cast<uint64_t>(obj);
            std::memcpy(&storage[i], &v, sizeof(v));
            params[i] = &storage[i];
        } else if (c == 'f') {
            float v = py::cast<float>(obj);
            std::memcpy(&storage[i], &v, sizeof(v));
            params[i] = &storage[i];
        } else {
            throw std::invalid_argument(std::string("Unknown arg_spec char: ") + c);
        }
    }

    check_cu(
        CudaApis::get().cuLaunchKernel(
            reinterpret_cast<CUfunction>(func_handle),
            gx, gy, gz, bx, by, bz,
            shared_mem,
            reinterpret_cast<CUstream>(stream_handle),
            params,
            nullptr),
        "cuLaunchKernel");
}

PYBIND11_MODULE(_immortal_cuda, m) {
    m.doc() = "Immortal zero-nvcc NVRTC + CUDA Driver launcher for PyTorch";
    m.def("nvrtc_version", &nvrtc_version);
    m.def("compile_cu", &compile_cu);
    m.def("load_module", &load_module);
    m.def("unload_module", &unload_module);
    m.def("get_function", &get_function);
    m.def("launch", &launch);
}
