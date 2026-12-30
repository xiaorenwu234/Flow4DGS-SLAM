// NVOFA (NVIDIA Optical Flow Accelerator) minimal pybind11/torch extension.
// Calls the dedicated OFA ASIC via libnvidia-opticalflow (driver 595.84);
// zero CUDA-SM compute for the flow itself. Returns grid flow (S10.5 ->
// float px) + hardware matching cost (uint8, lower = more confident).
// Isomorphic build to submodules/diff-gaussian-rasterization (CUDAExtension).
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <nvOpticalFlowCommon.h>
#include <nvOpticalFlowCuda.h>
#include <vector>
#include <stdexcept>
#include <string>

#define OF_CHECK(call)                                                        \
  do {                                                                        \
    NV_OF_STATUS s_ = (call);                                                 \
    if (s_ != NV_OF_SUCCESS) {                                                \
      throw std::runtime_error(std::string("NVOFA error ") +                  \
                               std::to_string((int)s_) + " at " #call);       \
    }                                                                         \
  } while (0)

#define CU_CHECK(call)                                                        \
  do {                                                                        \
    CUresult r_ = (call);                                                     \
    if (r_ != CUDA_SUCCESS) {                                                 \
      throw std::runtime_error(std::string("CUDA driver error ") +            \
                               std::to_string((int)r_) + " at " #call);       \
    }                                                                         \
  } while (0)

static NV_OF_CUDA_API_FUNCTION_LIST g_of;
static bool g_api_ready = false;

static void ensure_api() {
  if (g_api_ready) return;
  OF_CHECK(NvOFAPICreateInstanceCuda(NV_OF_API_VERSION, &g_of));
  g_api_ready = true;
}

// RGB uint8 (H,W,3) -> grayscale planar (H,W), BT.601 luma.
__global__ void rgb2gray_kernel(const uint8_t* __restrict__ rgb,
                                uint8_t* __restrict__ gray, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const uint8_t* p = rgb + 3 * i;
    int y = (77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8;
    gray[i] = (uint8_t)min(y, 255);
  }
}

static CUcontext get_primary_ctx() {
  CUdevice dev;
  CUcontext ctx;
  int dev_idx = 0;
  TORCH_CHECK(cudaGetDevice(&dev_idx) == cudaSuccess, "cudaGetDevice failed");
  dev = (CUdevice)dev_idx;
  CU_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
  CU_CHECK(cuCtxSetCurrent(ctx));
  return ctx;
}

struct Caps {
  int supported, grid1, grid2, grid4, hint;
  int wmin, hmin, wmax, hmax;
};

Caps caps() {
  ensure_api();
  CUcontext ctx = get_primary_ctx();
  NvOFHandle h = nullptr;
  OF_CHECK(g_of.nvCreateOpticalFlowCuda(ctx, &h));
  Caps c{};
  uint32_t v = 0, sz = sizeof(v);
  c.supported = 1;
  auto q = [&](NV_OF_CAPS k) {
    NV_OF_STATUS s = g_of.nvOFGetCaps(h, k, &v, &sz);
    return s == NV_OF_SUCCESS ? (int)v : -1;
  };
  uint32_t grids = 0;
  if (g_of.nvOFGetCaps(h, NV_OF_CAPS_SUPPORTED_OUTPUT_GRID_SIZES, &grids, &sz) == NV_OF_SUCCESS) {
    c.grid1 = (grids & NV_OF_OUTPUT_VECTOR_GRID_SIZE_1) != 0;
    c.grid2 = (grids & NV_OF_OUTPUT_VECTOR_GRID_SIZE_2) != 0;
    c.grid4 = (grids & NV_OF_OUTPUT_VECTOR_GRID_SIZE_4) != 0;
  }
  c.wmin = q(NV_OF_CAPS_WIDTH_MIN);
  c.hmin = q(NV_OF_CAPS_HEIGHT_MIN);
  c.wmax = q(NV_OF_CAPS_WIDTH_MAX);
  c.hmax = q(NV_OF_CAPS_HEIGHT_MAX);
  g_of.nvOFDestroy(h);
  return c;
}

class OFSession {
 public:
  OFSession(int width, int height, int grid, int perf, bool cost)
      : w_(width), h_(height), grid_(grid), cost_(cost) {
    ensure_api();
    ctx_ = get_primary_ctx();
    OF_CHECK(g_of.nvCreateOpticalFlowCuda(ctx_, &of_));
    NV_OF_INIT_PARAMS ip{};
    ip.width = w_;
    ip.height = h_;
    ip.outGridSize = (grid == 1) ? NV_OF_OUTPUT_VECTOR_GRID_SIZE_1
                     : (grid == 2) ? NV_OF_OUTPUT_VECTOR_GRID_SIZE_2
                                   : NV_OF_OUTPUT_VECTOR_GRID_SIZE_4;
    ip.hintGridSize = NV_OF_HINT_VECTOR_GRID_SIZE_UNDEFINED;
    ip.mode = NV_OF_MODE_OPTICALFLOW;
    ip.perfLevel = (perf == 5) ? NV_OF_PERF_LEVEL_SLOW
                   : (perf == 20) ? NV_OF_PERF_LEVEL_FAST
                                  : NV_OF_PERF_LEVEL_MEDIUM;
    ip.enableExternalHints = NV_OF_FALSE;
    ip.enableOutputCost = cost ? NV_OF_TRUE : NV_OF_FALSE;
    ip.hPrivData = nullptr;
    ip.disparityRange = NV_OF_STEREO_DISPARITY_RANGE_UNDEFINED;
    ip.enableRoi = NV_OF_FALSE;
    OF_CHECK(g_of.nvOFInit(of_, &ip));
    gw_ = (w_ + grid_ - 1) / grid_;
    gh_ = (h_ + grid_ - 1) / grid_;
    in0_ = make_input_buf();
    in1_ = make_input_buf();
    NV_OF_CUDA_BUFFER_STRIDE_INFO si{};
    OF_CHECK(g_of.nvOFGPUBufferGetStrideInfo(in0_, &si));
    in_stride_ = si.strideInfo[0].strideXInBytes;
    NV_OF_BUFFER_DESCRIPTOR od{};
    od.width = gw_;
    od.height = gh_;
    od.bufferUsage = NV_OF_BUFFER_USAGE_OUTPUT;
    od.bufferFormat = NV_OF_BUFFER_FORMAT_SHORT2;
    OF_CHECK(g_of.nvOFCreateGPUBufferCuda(of_, &od, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &out_));
    NV_OF_CUDA_BUFFER_STRIDE_INFO so{};
    OF_CHECK(g_of.nvOFGPUBufferGetStrideInfo(out_, &so));
    out_stride_ = so.strideInfo[0].strideXInBytes;
    if (cost_) {
      NV_OF_BUFFER_DESCRIPTOR cd{};
      cd.width = gw_;
      cd.height = gh_;
      cd.bufferUsage = NV_OF_BUFFER_USAGE_COST;
      cd.bufferFormat = NV_OF_BUFFER_FORMAT_UINT8;
      OF_CHECK(g_of.nvOFCreateGPUBufferCuda(of_, &cd, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &costb_));
      NV_OF_CUDA_BUFFER_STRIDE_INFO sc{};
      OF_CHECK(g_of.nvOFGPUBufferGetStrideInfo(costb_, &sc));
      cost_stride_ = sc.strideInfo[0].strideXInBytes;
    }
    flow_ptr_ = (void*)g_of.nvOFGPUBufferGetCUdeviceptr(out_);
    if (cost_) cost_ptr_ = (void*)g_of.nvOFGPUBufferGetCUdeviceptr(costb_);
  }

  ~OFSession() {
    if (in0_) g_of.nvOFDestroyGPUBufferCuda(in0_);
    if (in1_) g_of.nvOFDestroyGPUBufferCuda(in1_);
    if (out_) g_of.nvOFDestroyGPUBufferCuda(out_);
    if (costb_) g_of.nvOFDestroyGPUBufferCuda(costb_);
    if (of_) g_of.nvOFDestroy(of_);
  }

  // cur, prev: CUDA uint8 (H,W,3) contiguous. Returns (flow float32 (gh,gw,2)
  // in pixels, backward cur->prev convention of the ASIC; cost uint8 (gh,gw)).
  std::vector<torch::Tensor> execute(torch::Tensor cur, torch::Tensor prev) {
    TORCH_CHECK(cur.is_cuda() && prev.is_cuda(), "inputs must be CUDA");
    TORCH_CHECK(cur.scalar_type() == torch::kUInt8 && prev.scalar_type() == torch::kUInt8,
                "inputs must be uint8");
    TORCH_CHECK(cur.size(0) == h_ && cur.size(1) == w_ && cur.size(2) == 3,
                "shape mismatch with session");
    // default stream (this conda env lacks cusparse.h, so avoid
    // ATen/cuda/CUDAContext.h; callers use the default stream).
    cudaStream_t stream = 0;
    int n = w_ * h_;
    auto gray0 = torch::empty({h_, w_}, cur.options());
    auto gray1 = torch::empty({h_, w_}, cur.options());
    int blocks = (n + 255) / 256;
    rgb2gray_kernel<<<blocks, 256, 0, stream>>>(cur.data_ptr<uint8_t>(),
                                                gray0.data_ptr<uint8_t>(), n);
    rgb2gray_kernel<<<blocks, 256, 0, stream>>>(prev.data_ptr<uint8_t>(),
                                                gray1.data_ptr<uint8_t>(), n);
    void* p0 = (void*)g_of.nvOFGPUBufferGetCUdeviceptr(in0_);
    void* p1 = (void*)g_of.nvOFGPUBufferGetCUdeviceptr(in1_);
    // OFA buffers may be pitch-aligned: copy row-wise with the real stride.
    cudaMemcpy2DAsync(p0, in_stride_, gray0.data_ptr(), w_, w_, h_,
                      cudaMemcpyDeviceToDevice, stream);
    cudaMemcpy2DAsync(p1, in_stride_, gray1.data_ptr(), w_, w_, h_,
                      cudaMemcpyDeviceToDevice, stream);
    cudaStreamSynchronize(stream);  // OFA reads inputs via its own path
    NV_OF_EXECUTE_INPUT_PARAMS ep{};
    ep.inputFrame = in0_;
    ep.referenceFrame = in1_;
    ep.externalHints = nullptr;
    ep.disableTemporalHints = NV_OF_TRUE;  // independent pairs, no temporal hint
    ep.padding = 0;
    ep.hPrivData = nullptr;
    ep.numRois = 0;
    ep.roiData = nullptr;
    NV_OF_EXECUTE_OUTPUT_PARAMS op{};
    op.outputBuffer = out_;
    op.outputCostBuffer = cost_ ? costb_ : nullptr;
    op.hPrivData = nullptr;
    OF_CHECK(g_of.nvOFExecute(of_, &ep, &op));
    auto flow_raw = torch::empty({gh_, gw_, 2},
                                 torch::TensorOptions().dtype(torch::kInt16).device(cur.device()));
    cudaMemcpy2DAsync(flow_raw.data_ptr(), gw_ * 4, flow_ptr_, out_stride_,
                      gw_ * 4, gh_, cudaMemcpyDeviceToDevice, stream);
    torch::Tensor cost_t;
    if (cost_) {
      cost_t = torch::empty({gh_, gw_},
                            torch::TensorOptions().dtype(torch::kUInt8).device(cur.device()));
      cudaMemcpy2DAsync(cost_t.data_ptr(), gw_, cost_ptr_, cost_stride_,
                        gw_, gh_, cudaMemcpyDeviceToDevice, stream);
    } else {
      cost_t = torch::empty({0}, torch::TensorOptions().dtype(torch::kUInt8).device(cur.device()));
    }
    cudaStreamSynchronize(stream);
    auto flow = flow_raw.to(torch::kFloat32).div_(32.0f);  // S10.5 -> px
    return {flow, cost_t};
  }

  int gw() const { return gw_; }
  int gh() const { return gh_; }

 private:
  NvOFGPUBufferHandle make_input_buf() {
    NV_OF_BUFFER_DESCRIPTOR bd{};
    bd.width = w_;
    bd.height = h_;
    bd.bufferUsage = NV_OF_BUFFER_USAGE_INPUT;
    bd.bufferFormat = NV_OF_BUFFER_FORMAT_GRAYSCALE8;
    NvOFGPUBufferHandle b = nullptr;
    OF_CHECK(g_of.nvOFCreateGPUBufferCuda(of_, &bd, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &b));
    return b;
  }

  int w_, h_, grid_, gw_, gh_;
  uint32_t in_stride_ = 0, out_stride_ = 0, cost_stride_ = 0;
  bool cost_;
  CUcontext ctx_ = nullptr;
  NvOFHandle of_ = nullptr;
  NvOFGPUBufferHandle in0_ = nullptr, in1_ = nullptr, out_ = nullptr, costb_ = nullptr;
  void* flow_ptr_ = nullptr;
  void* cost_ptr_ = nullptr;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("caps", &caps, "query OFA caps on current device");
  py::class_<Caps>(m, "Caps")
      .def_readonly("supported", &Caps::supported)
      .def_readonly("grid1", &Caps::grid1)
      .def_readonly("grid2", &Caps::grid2)
      .def_readonly("grid4", &Caps::grid4)
      .def_readonly("wmin", &Caps::wmin)
      .def_readonly("hmin", &Caps::hmin)
      .def_readonly("wmax", &Caps::wmax)
      .def_readonly("hmax", &Caps::hmax);
  py::class_<OFSession>(m, "OFSession")
      .def(py::init<int, int, int, int, bool>(),
           py::arg("width"), py::arg("height"), py::arg("grid") = 4,
           py::arg("perf") = 10, py::arg("cost") = true)
      .def("execute", &OFSession::execute)
      .def_property_readonly("gw", &OFSession::gw)
      .def_property_readonly("gh", &OFSession::gh);
}