inline void mx_check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
__global__ void retile(unsigned *w, int K) {
    extern __shared__ unsigned raw[];
    // Compact four 16-row groups in order. The write cursor never overtakes
    // the next unread group. Only this CTA owns the 64-row interval.
    const int H = K/128, stride = 25*H;
    w += blockIdx.x*1600*H;
    auto sc = raw+400*H;
    for (int m=0; m<4; ++m) {
        for (int i=threadIdx.x; i<400*H; i+=256) raw[i]=w[m*400*H+i];
        __syncthreads();
        for (int i=threadIdx.x; i<H*128; i+=256) {
            int h=i/128, u=i%128/32, lane=i%32;
            auto row=raw+(lane%16)*stride;
            auto p=row+24*h+(lane/16)*3+6*u;
            for (int j=0; j<3; ++j) w[m*384*H+3*i+j]=p[j];
            if (i%128<16) sc[(h*16+lane)*4+m]=row[24*H+h];
        }
        __syncthreads();
    }
    for (int i=threadIdx.x; i<64*H; i+=256) w[1536*H+i]=sc[i];
}

__device__ __forceinline__ unsigned mx_scale_word(const void *w, int H, int group, int h, int lane) {
    const unsigned *sc = static_cast<const unsigned*>(w)+(group/4*1600+1536)*H;
    return sc[(16*h+lane)*4+group%4];
}

// TMA supplies the 4 padding bytes per 12-byte fragment in shared memory.
// Only the compact bytes count towards the transaction barrier, not the padding.
struct alignas(64) MxMap { unsigned long long words[16]; };
static_assert(sizeof(MxMap) == sizeof(CUtensorMap));
struct MxMaps { MxMap code; const uint4 *base; };
inline auto mx_encoder() {
    static const auto encode = [] {
        void *fn = nullptr;
        cudaDriverEntryPointQueryResult status{};
        mx_check(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status));
        if (!fn || status != cudaDriverEntryPointSuccess) throw std::runtime_error("MXFP6 tensor map API unavailable");
        return reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(fn);
    }();
    return encode;
}
inline MxMaps mx_maps(const void *w, int K, int N, bool prompt) {
    MxMaps out{};
    if (!N) return out;
    const auto encode = mx_encoder();
    const unsigned H = K / 128;
    const cuuint64_t dim[] = {128, 16ULL*H, 4, cuuint64_t(N/64)};
    const cuuint64_t stride[] = {96,1536ULL*H,6400ULL*H};
    const cuuint32_t box[] = {128, prompt ? 8u : (K==2048 ? 256u : 128u), prompt ? 4u : 1u, prompt ? 2u : 1u};
    const cuuint32_t step[] = {1,1,1,1};
    CUtensorMap tm{};
    // Decode sweeps K within a single group. Flatten the four contiguous
    // code groups into one dimension and leave scales outside the TMA box.
    const cuuint64_t dim_d[] = {128,64ULL*H,cuuint64_t(N/64)};
    const cuuint64_t stride_d[] = {96,6400ULL*H};
    if (encode(&tm, CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B, prompt ? 4 : 3, const_cast<void*>(w),
               prompt ? dim : dim_d, prompt ? stride : stride_d, box, step,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("MXFP6 tensor map: invalid base, shape or stride");
    std::memcpy(&out.code,&tm,sizeof tm);
    out.base=static_cast<const uint4*>(w);
    return out;
}
__device__ __forceinline__ unsigned mx_shared(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mx_wait(unsigned bar, unsigned phase) {
    unsigned done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done) : "r"(bar),"r"(phase) : "memory");
    } while (!done);
}
__device__ __forceinline__ void mx_operand(unsigned *a, const uint4 *src) {
    asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b6x16_p32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(mx_shared(src)) : "memory");
}
template<bool Pair> constexpr int mx_bytes = 128 + 8192 + 2*(Pair ? 16 : 8)*2048;

template<bool E2, bool Pair>
__global__ void __launch_bounds__(256) mx6_bulk_kernel(const uint4 *w, const Act *x, float *y, int N, int T,
                                                       const uint4 *gate, float *z, int nz,
        const __grid_constant__ MxMaps main_map, const __grid_constant__ MxMaps gate_map) {
    extern __shared__ __align__(128) unsigned char mem[];
    auto bar = (unsigned long long*)mem;
    auto sums = (float*)(mem+128);
    auto slots = (uint4*)(mem+128+8192);
    constexpr int groups = Pair ? 16 : 8, nb = Pair ? 64 : 128;
    int tid = threadIdx.x, wp = tid/32, lane = tid%32, g = lane/4, l = lane%4;
    int first = blockIdx.x, step = gridDim.x, t0 = blockIdx.y*8;
    int count = Pair ? ((N+nz)/16-1-first)/step+1 : 4;
    auto issue = [&](int i) {
        int tile = first + i*step;
        bool second = Pair && tile >= N/16;
        int row = Pair ? tile - (second ? N/16 : 0) : first;
        int h = Pair ? 0 : i*8;
        auto dst = slots + (i&1)*groups*128;
        unsigned bb = mx_shared(bar+(i&1));
        auto map = second ? &gate_map : &main_map;
        int start = ((row%4)*(Pair ? 16 : 32)+h)*16;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bb),"r"(groups*1536) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1,{0,%2,%3}], [%4];"
                     :: "r"(mx_shared(dst)), "l"(&map->code), "r"(start), "r"(row/4), "r"(bb) : "memory");
    };
    if (!tid) {
        for (int q=0;q<2;q++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(bar+q)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        issue(0);
        if (count>1) issue(1);
    }
    __syncthreads();
    pdl_wait();
    struct X { unsigned lo, hi, d; };
    X cache[8];
    auto readx = [&](int k) {
        auto &b = x[min(t0+g,T-1)*nb+k];
        return X{b.val[l],b.val[l+4],b.d};
    };
    if constexpr (Pair) {
#pragma unroll
        for (int j=0;j<8;j++) cache[j]=readx(4*wp+(j/4)*32+j%4);
    }
    // Overlap the next iteration's global scale loads with this iteration's
    // tensor operations instead of waiting for a dependent load at the MMA.
    struct Exponents { unsigned v[groups/8]; };
    auto prefetch = [&](int i) {
        int idx = first+i*step;
        bool second = Pair && idx>=N/16;
        int group = Pair ? idx-(second ? N/16 : 0) : first;
        Exponents words;
#pragma unroll
        for (int j=0;j<groups/8;j++)
            words.v[j]=mx_scale_word(second ? gate : w,Pair ? 16 : 32,group,
                                     (Pair ? 0 : i*8)+wp+8*j,g+8*(lane&1));
        return words;
    };
    Exponents next = prefetch(0);
    float c[4]={};
    for (int i=0;i<count;i++) {
        if constexpr (Pair) for (int j=0;j<4;j++) c[j]=0;
        const Exponents scales_now=next;
        if(i+1<count) next=prefetch(i+1);
        mx_wait(mx_shared(bar+(i&1)),(i>>1)&1);
        auto stage = slots+(i&1)*groups*128;
#pragma unroll
        for (int j=0;j<groups/8;j++) {
            auto tile = stage+(wp+8*j)*128;
            unsigned scales = scales_now.v[j];
#pragma unroll
            for (int u=0;u<4;u++) {
                unsigned a[4];
                mx_operand(a,tile+u*32+lane);
                X b=Pair ? cache[4*j+u] : readx(i*32+4*wp+u);
                dot<E2>(c,a,b.lo,b.hi,(scales>>(8*u))&255,b.d);
            }
        }
        float *red=sums+(i&1)*1024;
        bool emit=Pair || i==count-1;
        if (emit) {
#pragma unroll
            for (int j=0;j<2;j++)
                reinterpret_cast<float2*>(red)[wp*64+(g+8*j)*4+l]=make_float2(c[2*j],c[2*j+1]);
        }
        if (i==count-1) pdl_launch_dependents();
        __syncthreads();
        if (!tid && i+2<count) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i+2);
        }
        if (emit && tid<128 && t0+tid%8<T) {
            int r=16*(Pair ? first+i*step : first)+tid/8;
            bool second=Pair && r>=N;
            auto rr=red+tid;
            float v=((rr[0]+rr[512])+(rr[128]+rr[640]))+((rr[256]+rr[768])+(rr[384]+rr[896]));
            (second ? z : y)[(t0+tid%8)*(second ? nz : N)+r-(second ? N : 0)]=v;
        }
    }
}
template<bool E2>
void bulk_launch(const void *w,const void *x,void *y,int K,int N,int T,cudaStream_t stream,
                 const void *gate,float *z,int nz) {
    bool pair=K==2048;
    if ((!pair && nz) || nz%16) throw std::invalid_argument("MXFP6 pair shape");
    auto fn=pair ? mx6_bulk_kernel<E2,true> : mx6_bulk_kernel<E2,false>;
    int dev, sms;
    mx_check(cudaGetDevice(&dev));
    mx_check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev));
    int bytes=pair ? mx_bytes<true> : mx_bytes<false>;
    if (pair) mx_check(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    dim3 grid(pair ? std::min(sms,(N+nz)/16) : N/16,(T+7)/8);
    launch_pdl(fn,grid,256,bytes,stream,(const uint4*)w,(const Act*)x,(float*)y,N,T,(const uint4*)gate,z,nz,
               mx_maps(w,K,N,false),mx_maps(gate,K,nz,false));
    mx_check(cudaGetLastError());
}
