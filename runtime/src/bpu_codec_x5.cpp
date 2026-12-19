#include <dnn/hb_dnn.h>
#include <dnn/hb_dnn_status.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct BpuCodecCtx {
    hbPackedDNNHandle_t packed = nullptr;
    hbDNNHandle_t handle = nullptr;
    hbDNNTensor in = {};
    hbDNNTensor out = {};
    int in_elems = 0;
    int out_elems = 0;
};

static void copy_with_stride_in(const float* src, void* dst_raw, const hbDNNTensorProperties& p) {
    const int* vs = p.validShape.dimensionSize;
    const int* as = p.alignedShape.dimensionSize;
    if (vs[0] == as[0] && vs[1] == as[1] && vs[2] == as[2] && vs[3] == as[3]) {
        std::memcpy(dst_raw, src, p.alignedByteSize);
        return;
    }
    size_t st[4];
    if (p.stride[3] > 0) {
        for (int i = 0; i < 4; ++i) st[i] = p.stride[i];
    } else {
        st[3] = sizeof(float);
        for (int i = 2; i >= 0; --i) st[i] = st[i + 1] * as[i + 1];
    }
    char* dst = reinterpret_cast<char*>(dst_raw);
    std::memset(dst, 0, p.alignedByteSize);
    for (int c = 0; c < vs[1]; ++c) {
        for (int h = 0; h < vs[2]; ++h) {
            std::memcpy(dst + c * st[1] + h * st[2],
                        src + ((size_t)c * vs[2] + h) * vs[3],
                        (size_t)vs[3] * sizeof(float));
        }
    }
}

static void copy_with_stride_out(const void* src_raw, float* dst, const hbDNNTensorProperties& p) {
    const int* vs = p.validShape.dimensionSize;
    const int* as = p.alignedShape.dimensionSize;
    if (vs[0] == as[0] && vs[1] == as[1] && vs[2] == as[2] && vs[3] == as[3]) {
        std::memcpy(dst, src_raw, p.alignedByteSize);
        return;
    }
    size_t st[4];
    if (p.stride[3] > 0) {
        for (int i = 0; i < 4; ++i) st[i] = p.stride[i];
    } else {
        st[3] = sizeof(float);
        for (int i = 2; i >= 0; --i) st[i] = st[i + 1] * as[i + 1];
    }
    const char* src = reinterpret_cast<const char*>(src_raw);
    for (int c = 0; c < vs[1]; ++c) {
        for (int h = 0; h < vs[2]; ++h) {
            std::memcpy(dst + ((size_t)c * vs[2] + h) * vs[3],
                        src + c * st[1] + h * st[2],
                        (size_t)vs[3] * sizeof(float));
        }
    }
}

extern "C" {

void* bpu_codec_load(const char* bin_path) {
    auto* ctx = new BpuCodecCtx();
    const char* path = bin_path;
    int32_t ret = hbDNNInitializeFromFiles(&ctx->packed, &path, 1);
    if (ret != 0) { fprintf(stderr, "bpu_codec: init failed %d\n", ret); delete ctx; return nullptr; }
    const char** names = nullptr;
    int32_t n = 0;
    ret = hbDNNGetModelNameList(&names, &n, ctx->packed);
    if (ret != 0 || n < 1) { delete ctx; return nullptr; }
    ret = hbDNNGetModelHandle(&ctx->handle, ctx->packed, names[0]);
    if (ret != 0) { delete ctx; return nullptr; }
    ret = hbDNNGetInputTensorProperties(&ctx->in.properties, ctx->handle, 0);
    if (ret != 0) { delete ctx; return nullptr; }
    ret = hbSysAllocCachedMem(&ctx->in.sysMem[0], ctx->in.properties.alignedByteSize);
    if (ret != 0) { fprintf(stderr, "bpu_codec: alloc in failed %d\n", ret); delete ctx; return nullptr; }
    ret = hbDNNGetOutputTensorProperties(&ctx->out.properties, ctx->handle, 0);
    if (ret != 0) { delete ctx; return nullptr; }
    ret = hbSysAllocCachedMem(&ctx->out.sysMem[0], ctx->out.properties.alignedByteSize);
    if (ret != 0) { fprintf(stderr, "bpu_codec: alloc out failed %d\n", ret); delete ctx; return nullptr; }
    return ctx;
}

int bpu_codec_infer(void* p, const float* dec_in, float* pcm_out) {
    auto* ctx = reinterpret_cast<BpuCodecCtx*>(p);
    copy_with_stride_in(dec_in, ctx->in.sysMem[0].virAddr, ctx->in.properties);
    hbSysFlushMem(&ctx->in.sysMem[0], HB_SYS_MEM_CACHE_CLEAN);
    hbDNNInferCtrlParam ctrl;
    HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
    hbDNNTaskHandle_t task = nullptr;
    hbDNNTensor* out_ptr = &ctx->out;
    int32_t ret = hbDNNInfer(&task, &out_ptr, &ctx->in, ctx->handle, &ctrl);
    if (ret != 0) { fprintf(stderr, "bpu_codec: infer failed %d\n", ret); return ret; }
    ret = hbDNNWaitTaskDone(task, 0);
    hbDNNReleaseTask(task);
    if (ret != 0) { fprintf(stderr, "bpu_codec: wait failed %d\n", ret); return ret; }
    hbSysFlushMem(&ctx->out.sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE);
    copy_with_stride_out(ctx->out.sysMem[0].virAddr, pcm_out, ctx->out.properties);
    return 0;
}

void bpu_codec_free(void* p) {
    if (!p) return;
    auto* ctx = reinterpret_cast<BpuCodecCtx*>(p);
    hbSysFreeMem(&ctx->in.sysMem[0]);
    hbSysFreeMem(&ctx->out.sysMem[0]);
    hbDNNRelease(ctx->packed);
    delete ctx;
}

} // extern C
