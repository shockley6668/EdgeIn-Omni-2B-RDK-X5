#include <dnn/hb_dnn.h>
#include <dnn/hb_dnn_status.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct BpuAudioCtx {
    hbPackedDNNHandle_t packed = nullptr;
    hbDNNHandle_t handle = nullptr;
    hbDNNTensor in[3] = {};
    hbDNNTensor out = {};
};

extern "C" {

void* bpu_audio_load(const char* bin_path) {
    auto* ctx = new BpuAudioCtx();
    const char* path = bin_path;
    int32_t ret = hbDNNInitializeFromFiles(&ctx->packed, &path, 1);
    if (ret != 0) { fprintf(stderr, "bpu_audio: init failed %d\n", ret); delete ctx; return nullptr; }
    const char** names = nullptr;
    int32_t n = 0;
    ret = hbDNNGetModelNameList(&names, &n, ctx->packed);
    if (ret != 0 || n < 1) { delete ctx; return nullptr; }
    ret = hbDNNGetModelHandle(&ctx->handle, ctx->packed, names[0]);
    if (ret != 0) { delete ctx; return nullptr; }
    for (int i = 0; i < 3; ++i) {
        ret = hbDNNGetInputTensorProperties(&ctx->in[i].properties, ctx->handle, i);
        if (ret != 0) { delete ctx; return nullptr; }
        ret = hbSysAllocCachedMem(&ctx->in[i].sysMem[0], ctx->in[i].properties.alignedByteSize);
        if (ret != 0) { fprintf(stderr, "bpu_audio: alloc in[%d] failed %d\n", i, ret); delete ctx; return nullptr; }
    }
    ret = hbDNNGetOutputTensorProperties(&ctx->out.properties, ctx->handle, 0);
    if (ret != 0) { delete ctx; return nullptr; }
    ret = hbSysAllocCachedMem(&ctx->out.sysMem[0], ctx->out.properties.alignedByteSize);
    if (ret != 0) { fprintf(stderr, "bpu_audio: alloc out failed %d\n", ret); delete ctx; return nullptr; }
    return ctx;
}

int bpu_audio_infer(void* p, const float* xm, const float* xo, const float* gate, float* out_buf) {
    auto* ctx = reinterpret_cast<BpuAudioCtx*>(p);
    const float* srcs[3] = {xm, xo, gate};
    for (int i = 0; i < 3; ++i) {
        std::memcpy(ctx->in[i].sysMem[0].virAddr, srcs[i], ctx->in[i].properties.alignedByteSize);
        hbSysFlushMem(&ctx->in[i].sysMem[0], HB_SYS_MEM_CACHE_CLEAN);
    }
    hbDNNInferCtrlParam ctrl;
    HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
    hbDNNTaskHandle_t task = nullptr;
    hbDNNTensor* out_ptr = &ctx->out;
    int32_t ret = hbDNNInfer(&task, &out_ptr, ctx->in, ctx->handle, &ctrl);
    if (ret != 0) { fprintf(stderr, "bpu_audio: infer failed %d\n", ret); return ret; }
    ret = hbDNNWaitTaskDone(task, 0);
    hbDNNReleaseTask(task);
    if (ret != 0) { fprintf(stderr, "bpu_audio: wait failed %d\n", ret); return ret; }
    hbSysFlushMem(&ctx->out.sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE);
    std::memcpy(out_buf, ctx->out.sysMem[0].virAddr, ctx->out.properties.alignedByteSize);
    return 0;
}

void bpu_audio_free(void* p) {
    if (!p) return;
    auto* ctx = reinterpret_cast<BpuAudioCtx*>(p);
    for (int i = 0; i < 3; ++i) hbSysFreeMem(&ctx->in[i].sysMem[0]);
    hbSysFreeMem(&ctx->out.sysMem[0]);
    hbDNNRelease(ctx->packed);
    delete ctx;
}

} // extern C
