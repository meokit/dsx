#include <initializer_list>
// FlashInfer Cake SM120 V4.1. A one-row page makes data and scale
// footers contiguous and keeps DSX's physical ring indices unchanged.
#include "cake_sparse_mla_dsv41_mixed_kernels.h"
#include <cuda_fp8.h>
#include <cuda_fp4.h>
namespace cake = cake_sm120_dsv41_mixed;
using bf = __nv_bfloat16;
template<bool Extra>
__global__ void pack(const float *x, unsigned char *dst, unsigned char *ring, int pos, int w, int n) {
    int r = blockIdx.x, t = threadIdx.x;
    constexpr int bytes = Extra ? 288 : 528;
    float v = x[r*512+t], m = fabsf(v);
    for (int o=Extra ? 8 : 16; o; o/=2) m = fmaxf(m,__shfl_xor_sync(~0u,m,o));
    unsigned char b, scale;
    if constexpr (Extra) {
        __nv_fp8_e4m3 s(fminf(448.f,fmaxf(m/6.f,0x1p-9f)));
        scale = s.__x;
        float a = v/float(s);
        float other = __shfl_xor_sync(~0u,a,1);
        b = __nv_fp4x2_e2m1(make_float2(a,other)).__x;
    } else {
        float f = fmaxf(m,1e-4f)/448.f;
        scale = (__float_as_uint(f)+0x7fffffu)>>23;
        b = __nv_fp8_e4m3(v/__uint_as_float(unsigned(scale)<<23)).__x;
    }
    auto store = [=] __device__ (unsigned char *p) {
        if constexpr (Extra) {
            if (!(t&1)) p[t/2]=b;
            if (!(t&15)) p[256+t/16]=scale;
        } else {
            p[t]=b;
            if (!(t&31)) p[512+t/32]=scale;
        }
    };
    store(dst+r*bytes);
    if (ring && r+w>=n) store(ring+((pos+r)%w)*bytes);
}
extern "C" int dsx_cake_pack(cudaStream_t s, const float *x, uint8_t *dst, uint8_t *ring, int pos, int w, int n, int extra) {
    if (!n) return 0;
    if (extra) pack<true><<<n,512,0,s>>>(x,dst,nullptr,0,0,n);
    else pack<false><<<n,512,0,s>>>(x,dst,ring,pos,w,n);
    return cudaGetLastError();
}
__global__ void narrow(const float *src,bf *dst) {
    int i=blockIdx.x*256+threadIdx.x;
    dst[i]=__float2bfloat16(src[i]);
}
__global__ void widen(const bf *src,float *dst) {
    int i=blockIdx.x*256+threadIdx.x;
    dst[i]=__bfloat162float(src[i]);
}
template<int H> static int decode(cudaStream_t s,float *q,uint8_t *win,int *wi,int w,
        uint8_t *extra,int *ci,int k,int pitch,float *sink,float *out,int n,
        uint8_t *scratch,size_t bytes,int chunks) {
    if (n<=0 || w<=0 || k<0 || pitch<k || chunks<1 || chunks>16) return cudaErrorInvalidValue;
    int splits=((w+63)/64+(k+63)/64+chunks-1)/chunks;
    size_t per=H*(1024+4)*(2+splits);
    int cap=int(bytes/per);
    if (!cap) return cudaErrorMemoryAllocation;
    for (int r=0;r<n;) {
        int t=min(cap,n-r);
        // Padded index pitch can differ from the visible prefix on TG.
        if (k && k!=pitch) t=1;
        int h=t*H;
        cake::DecodeArgs a{};
        a.q=(bf*)scratch;
        a.output=a.q+h*512;
        a.mid_out=a.output+h*512;
        a.out_lse=(float*)(a.mid_out+h*512*splits);
        a.mid_lse=a.out_lse+h;
        a.kv_cache=win; a.indices=wi+r*w;
        a.extra_kv_cache=k?extra:win; a.extra_indices=k?ci+r*pitch:a.indices;
        a.topk=w; a.extra_topk=k; a.attn_sink=sink;
        a.page_size=a.extra_page_size=1;
        a.page_stride_bytes=528; a.extra_page_stride_bytes=288;
        a.scratch_split_stride=splits; a.chunks_per_block=chunks;
        a.sm_scale=1.f/sqrtf(512.f); a.lse_scale=1.f;
        a.write_direct=splits==1; a.hb_major=1;
        narrow<<<h*2,256,0,s>>>(q+r*H*512,a.q);
        auto fn=k?cake::h64::decode_dual_default::launch:cake::h64::decode_default::launch;
        if constexpr (H==32) fn=k?cake::h32::decode_dual_default::launch:cake::h32::decode_default::launch;
        cudaError_t err=fn(a,dim3(H/32,t,splits),s);
        if (err!=cudaSuccess) return err;
        if (splits>1) {
            cake::MergeArgs m{a.mid_out,a.mid_lse,sink,a.output,a.out_lse,splits,splits,1.f,1};
            auto merge=H==32?cake::h32::merge_default::launch:cake::h64::merge_default::launch;
            err=merge(m,dim3(H,t),false,s);
            if (err!=cudaSuccess) return err;
        }
        widen<<<h*2,256,0,s>>>(a.output,out+r*H*512);
        if ((err=cudaGetLastError())!=cudaSuccess) return err;
        r+=t;
    }
    return 0;
}
extern "C" int dsx_cake_decode(cudaStream_t s,float *q,uint8_t *win,int *wi,int w,
        uint8_t *extra,int *ci,int k,int pitch,float *sink,float *out,int n,
        uint8_t *scratch,size_t bytes,int chunks) {
    return decode<64>(s,q,win,wi,w,extra,ci,k,pitch,sink,out,n,scratch,bytes,chunks);
}
extern "C" int dsx_cake_decode32(cudaStream_t s,float *q,uint8_t *win,int *wi,int w,
        uint8_t *extra,int *ci,int k,int pitch,float *sink,float *out,int n,
        uint8_t *scratch,size_t bytes,int chunks) {
    return decode<32>(s,q,win,wi,w,extra,ci,k,pitch,sink,out,n,scratch,bytes,chunks);
}
// Lazy CUDA library loading may synchronize a context. Finish module
// loading on both cards before DSX submits any cross-stream wait kernels.
static cudaError_t warm() {
    uint8_t *p=nullptr;
    size_t size=4<<20;
    auto rc=cudaMalloc(&p,size);
    if(rc!=cudaSuccess) return rc;
    rc=cudaMemset(p,0,size);
    auto q=(float*)p;
    auto win=p+131072;
    auto comp=win+128*528;
    auto idx=(int*)(comp+64*288);
    auto out=(float*)(idx+128);
    for(int i=0;i<2 && !rc;i++) {
        rc=(cudaError_t)dsx_cake_pack(nullptr,q,i?comp:win,nullptr,0,0,1,i);
        if(!rc) rc=(cudaError_t)dsx_cake_decode(nullptr,q,win,idx,128,comp,idx,i*64,64,nullptr,out,
                                                1,p+(1<<20),size-(1<<20),1);
        if(!rc) rc=(cudaError_t)dsx_cake_decode32(nullptr,q,win,idx,128,comp,idx,i*64,64,nullptr,out,
                                                1,p+(1<<20),size-(1<<20),1);
    }
    if(!rc) rc=cudaDeviceSynchronize();
    auto freed=cudaFree(p);
    return rc?rc:freed;
}
extern "C" int dsx_cake_init(int main, int peer) {
    cudaError_t rc=cudaSuccess;
    for(int device : {main,peer}) {
        rc=cudaSetDevice(device);
        if(!rc) rc=warm();
        if(rc) break;
    }
    auto back=cudaSetDevice(main);
    return rc?rc:back;
}
