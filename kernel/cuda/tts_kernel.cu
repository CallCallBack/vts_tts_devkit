/*























*/

#include <cuda_bf16.h>
#include <cuda_runtime.h> 


struct alignas(16) bf16x8{
    __nv_bfloat16 v[8];
};




__global__
    void predictor_kernel_m2_0(//每个线程一个y[i].x&&y元素计算,M=2
        const float* hid,
        const float* pred,// [1,1,2048] → [1,2,2048], X
        const float* w,//X@W, w[1024,2048],已转置
        const float2* b,//y=X@W+bias,b[2,1024]
        float2* y//[2,1024]
    ){
        int col=blockIdx.x*blockDim.x+threadIdx.x;
        if(col>=1024)return;

        float sum0=0.0f,sum1=0.0f;

        for(int i=0;i<2048;++i){//行列向量元2048长度
            sum0+=hid[i]*w[i+col*2048];
            sum1+=pred[i]*w[i+col*2048];
        }
        y[col].x=sum0+b[col].x;y[col].y=sum1+b[col].y;

    }
__global__
    void predictor_kernel_m1_0(//每个线程一个y[i]元素计算,M=1
        const float* x,//[1,1,2048]
        const float* w,//X@W, w[1024,2048],已转置扁平化
        const float* b,//y=X@W+bias,b[1,1024]
        float* y//[1,1024]
    ){
        int col=blockIdx.x*blockDim.x+threadIdx.x;
        if(col>=1024)return;

        float sum=0.0f;

        for(int i=0;i<2048;++i){//行列向量元2048长度
            sum+=x[i]*w[col*2048+i];
        }
        y[col]=sum+b[col];

    }
    
/*=====================================================================================*/   
template <int K = 2048,int N = 1024, int THREADS = 256>/*非类型模板+默认值，编译期确定，if (K % 8 == 0)
这类分支在编译期直接消解——编译器知道 K 是 2048，整个分支消失，优化性能，必须写在函数脸上*/
__global__
    void predictor_kernel_m2_1(//合并访存版本
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ w,//X@W, w[1024,2048],已转置
        const __nv_bfloat16* __restrict__ b,//y=X@W+bias,b[1,1024]，两行加同一个
        __nv_bfloat16* __restrict__ y//[2,1024]
    ){

        const int n    = blockIdx.x;
        const int tid  = threadIdx.x;
        const int lane = tid & 31;//tid & 31 = tid % 32，取 tid 的低 5 位
        const int warp = tid >> 5;//逻辑右移，tid >> 5  →  tid 除以 2^5 = 32 的商

        constexpr int VEC = 8;// 每个线程处理 8 个 bf16 元素
        const int off = tid * VEC;                 // K=2048、THREADS=256 时一轮到底，计算每个线程起始偏移
        const __nv_bfloat16* wrow = w + (long)n * K;
        static_assert(THREADS % 32 == 0, "THREADS 必须是 32 的倍数");

        const float4 wv = *reinterpret_cast<const float4*>(wrow + off);
        //reinterpret_cast按位重新解释，不改变数据存储模式，用模板内数据类型存储方式读取这一块内存
        //编译不会检查这种转换，这里是用来向量化读取，返回的是值
        const float4 x0v = *reinterpret_cast<const float4*>(x + off);
        const float4 x1v = *reinterpret_cast<const float4*>(x + K + off);
        
        //这里返回的是指针，是对上面的引用，16*2是因为M=2
        const __nv_bfloat162* w2  = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* x02 = reinterpret_cast<const __nv_bfloat162*>(&x0v);
        const __nv_bfloat162* x12 = reinterpret_cast<const __nv_bfloat162*>(&x1v);
        /*wv (16 B) = [ f0 | f1 | f2 | f3 ]          ← 4 个 float 槽
        按 bf16x2 看: [ b0 b1 | b2 b3 | b4 b5 | b6 b7 ]  ← 8 个 bf16
                        w2[0]  w2[1]   w2[2]    w2[3]
        存储解释永远是bf16，float4只是搬运，打带宽*/
    
        float a0 = 0.f, a1 = 0.f; 
    
        #pragma unroll  //循环展开优化,指令并行
        for (int j = 0; j < 4; ++j) {
        //打包的两个 bf16 拆开、各自无损扩展成 float
        const float2 wf = __bfloat1622float2(w2[j]);
        const float2 f0 = __bfloat1622float2(x02[j]);
        const float2 f1 = __bfloat1622float2(x12[j]);
        a0 = fmaf(wf.x, f0.x, a0); a0 = fmaf(wf.y, f0.y, a0);
        a1 = fmaf(wf.x, f1.x, a1); a1 = fmaf(wf.y, f1.y, a1);
    }
        //fmaf()标量运算，用于计算 x * y + z，但关键在于它只做一次舍入
        //__hfma()向量计算，但是没有带宽收益而且返回的是bf而非float，数值误差大
        

        

        #pragma unroll// warp 内归约
        for (int o = 16; o > 0; o>>=1){//o为当前 lane 从编号比自己大 delta的lane获取值
            a0+= __shfl_down_sync(0xffffffffu, a0, o);//树形归约，数据交换发生在寄存器文件内部
            a1+=__shfl_down_sync(0xffffffffu, a1, o);//__shfl_down_sync 让当前 lane 读取更高编号 lane 的 var 值
        }

        __shared__ float s0[THREADS / 32], s1[THREADS / 32];
        if (lane == 0) { s0[warp] = a0; s1[warp] = a1; }
        __syncthreads();

        if (warp == 0) {
        a0 = (lane < THREADS / 32) ? s0[lane] : 0.f;
        a1 = (lane < THREADS / 32) ? s1[lane] : 0.f;

        #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, o);
                a1 += __shfl_down_sync(0xffffffffu, a1, o);
            }


        if(lane==0&&warp==0 ){
            const float bias = __bfloat162float(b[n]);   // 读一次，两行共用
            y[n]=__float2bfloat16(a0+bias);//b[n]:bf->fl->bf,[1,1024]
            y[n+N]=__float2bfloat16(a1+bias);
        }


    }
    }

template <int K = 2048, int THREADS = 256>
__global__
    void predictor_kernel_m1_1(
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ w,
        const __nv_bfloat16* __restrict__ b,
        __nv_bfloat16* __restrict__ y
    ){
        const int n    = blockIdx.x;
        const int tid  = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;

        constexpr int VEC = 8;                    
        static_assert(K % (THREADS * VEC) == 0, "K 必须能被 THREADS*VEC 整除");//静态断言
        constexpr int ITERS = K / (THREADS * VEC); 
        const int off = tid * VEC;

        const __nv_bfloat16* wrow = w + (long)n * K;
        const float4 wv = *reinterpret_cast<const float4*>(wrow + off);
        const float4 xv = *reinterpret_cast<const float4*>(x + off);

        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        


        float acc=0.f;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __bfloat1622float2(w2[j]);
            const float2 xf = __bfloat1622float2(x2[j]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
        // warp 内归约
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);

        __shared__ float warp_sums[THREADS / 32];
        if (lane == 0) warp_sums[warp] = acc;
        __syncthreads();


        if (warp == 0) {
        acc = (lane < THREADS / 32) ? warp_sums[lane] : 0.f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0)
            y[n] = __float2bfloat16(acc + __bfloat162float(b[n]));
    }

    
    }

    
/*============================哒哒哒哒哒======================================*/
template <int K = 2048,int N = 1024, int THREADS = 256>
__global__
    void rmsnorm_bf16(//y[i]=(可学习缩放参数) * x[i] / sqrt( sigma[0,n] (x[k])^2 + 防除0极小值 )
        int n,
        float eps,//极小值
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ w,
        __nv_bfloat16* y
    ){
        __shared__ float ssum[32];//sigma放共享内存
        float local=0.f;
        for(int i= threadIdx.x ;i<n; i+= blockDim.x ){
            float v= __bfloat162float(x[i]);
            local+=v*v;
        }
        for (int o = 16; o; o >>= 1) local += __shfl_xor_sync(0xffffffffu, local, o);
        if ((threadIdx.x & 31) == 0) ssum[threadIdx.x >> 5] = local;
        __syncthreads();

        if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < blockDim.x / 32; ++i) s += ssum[i];
        ssum[0] = rsqrtf(s / N + eps);
    }
    __syncthreads();

    const float scale=ssum[0];
    for(int i=threadIdx.x;i<N;i+=blockDim.x){
        __nv_bfloat16 v = __float2bfloat16(__bfloat162float(x[i]) * scale);
        y[i] = __hmul(v, w[i]);  
    }

    }



// qraw [16*128], kraw/vraw [8*128]
// qout [16*128], Kc/Vc [8][17][128
__global__
    void qk_norm_rope_cache(//一个warp一个头,加入位置编码，写入cache
        const __nv_bfloat16* __restrict__ qraw,const __nv_bfloat16* __restrict__ kraw,
        const __nv_bfloat16* __restrict__ vraw,
        const __nv_bfloat16* qw,const __nv_bfloat16* kw,
        __nv_bfloat16* __restrict__ qout,
        __nv_bfloat16* __restrict__ kc,/*k cache*/__nv_bfloat16* __restrict__ vc,/*v cache*/
        const __nv_bfloat16* __restrict__ freq,//
        int pos/*当前 token 在序列里的位置*/,  float eps

    ){  
        const int warp=threadIdx.x >> 5/*第几个头 */,lane=threadIdx.x & 31;/*第几个lane*/
        if(warp>=24)return;

        const bool is_q=warp<16;
        const int head=is_q?warp:warp-16;//warp 0..15 处理 q 的 16 个头，warp 16..23 处理 k 的 8 个头
        const __nv_bfloat16* src=(is_q?qraw:kraw)+head*128;// 确定处理q还是k
        const __nv_bfloat16* w=is_q?qw:kw;
        __nv_bfloat16* dst =qout+head*128;

        const int d[4]={lane,lane+32,lane+64,lane+96};//lane在运行时确定
        /*一个 warp 32 个 lane，要覆盖 128 维，所以每个 lane 分 4 维
        把 128 维切成 4 段、每段 32 维，第 i 个 lane 从每段各取第 i 个*/
        float x[4];

        #pragma unroll
        for(int i=0;i<4;++i)x[i]=__bfloat162float(src[d[i]]);

        float ss=0.f;
        #pragma unroll
        for(int i=0;i<4;++i)ss+=x[i]*x[i];

        #pragma unroll
        for(int o=16;o;o>>=1)ss+=__shfl_xor_sync(0xffffffffu, ss, o);
        const float scale=rsqrtf(ss/128.f+eps);//RMSNorm 的  1/分母

        __nv_bfloat16 xn[4];// pair0 = (xn[0], xn[2]) 对应 (l, l+64)；pair1 = (xn[1], xn[3]) 对应 (l+32, l+96)
        #pragma unroll
        for(int i=0;i<4;++i){
            xn[i]=__hmul(__float2bfloat16(x[i]*scale),w[d[i]]);//FP16 标量乘法,四舍五入到最近偶数
        }


        __nv_bfloat16 y[4];
        #pragma unroll//RoPE:基于三角函数的位置编码
        for(int p=0;p<2;++p){
            const float ang=(float)pos*(float)freq[lane+p*32];
            const __nv_bfloat16 c=__float2bfloat16(cosf(ang));
            const __nv_bfloat16 sn=__float2bfloat16(sinf(ang));
            const __nv_bfloat16 a=xn[p],b=xn[p+2];
            y[p]     = __hsub(__hmul(a, c), __hmul(b, sn));   // a*cos - b*sin
            y[p + 2] = __hadd(__hmul(b, c), __hmul(a, sn));   // b*cos + a*sin
        }

        #pragma unroll
        for(int i=0;i<4;++i){
            if(is_q)dst[d[i]]=y[i];
            else kc[(head*17+pos)*128+d[i]]=y[i];//处理k,地址乘17
        }

        if(!is_q){
            #pragma unroll
            for(int i=0;i<4;++i){
                vc[(head*17+pos)*128+d[i]]=vraw[head*128+d[i]];
            }
        }
    }

__global__ void attn_decode(//每个warp算一个Q头
    const __nv_bfloat16* __restrict__ q,    // [16,128]，已 norm+rope
    const __nv_bfloat16* __restrict__ Kc,   // [8,17,128]
    const __nv_bfloat16* __restrict__ Vc,
    __nv_bfloat16* __restrict__ out,        // [16,128]
    int n_kv, float scale)
{
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kv = h >> 1;
    const int d0 = lane * 4;

    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = __bfloat162float(q[h * 128 + d0 + i]);

    __shared__ float sh[16][17];
    float* sc = sh[h];

    // QK^T
    for (int j = 0; j < n_kv; ++j) {
        const __nv_bfloat16* krow = Kc + (kv * 17 + j) * 128 + d0;
        float part = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) part += qv[i] * __bfloat162float(krow[i]);
        #pragma unroll
        for (int o = 16; o; o >>= 1) part += __shfl_down_sync(0xffffffffu, part, o);
        if (lane == 0) sc[j] = part * scale;
    }
    __syncwarp();

    // softmax（fp32）
    float m = -INFINITY;
    for (int j = 0; j < n_kv; ++j) m = fmaxf(m, sc[j]);
    float s = 0.f;
    for (int j = 0; j < n_kv; ++j) { sc[j] = __expf(sc[j] - m); s += sc[j]; }
    const float inv = 1.f / s;
    for (int j = 0; j < n_kv; ++j) sc[j] *= inv;

    // P·V
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < n_kv; ++j) {
        const __nv_bfloat16* vrow = Vc + (kv * 17 + j) * 128 + d0;
        const float p = sc[j];
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += p * __bfloat162float(vrow[i]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[h * 128 + d0 + i] = __float2bfloat16(acc[i]);
}


/*===================================MLP=================================*/
// xn: [1024] bf16；Wg/Wu: [3072,1024] 行主序；act: [3072] bf16
template<int k=1024,int threads=128>
__global__
    void gate_up_silu(//MLP中激活函数是SiLU,gate和up的融合算子
        const __nv_bfloat16* __restrict__ xn,
        const __nv_bfloat16* __restrict__ wg,
        const __nv_bfloat16* __restrict__ wu,
        __nv_bfloat16* __restrict__ act
    ){
        const int n=blockIdx.x;
        const int tid=threadIdx.x;
        constexpr int VEC =8;
        static_assert(k ==thread*VEC);

        __shared__ __nv_bfloat16 s_xn[k];
        __shared__ float s_red[2][thread/2];

        //一个线程16B(float4)数据，128*16B/sizeof(bfloat16)=1024
        *reinterpret_cast<float4*>(&s_xn[tid * VEC]) =
        *reinterpret_cast<const float4*>(xn + tid * VEC);
        __syncthreads();

        const int off = tid * VEC;
    const float4 g4 = *reinterpret_cast<const float4*>(Wg + (long)n * K + off);
    const float4 u4 = *reinterpret_cast<const float4*>(Wu + (long)n * K + off);
    const float4 x4 = *reinterpret_cast<const float4*>(&s_xn[off]);

    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g4);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u4);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x4);

    float ag = 0.f, au = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 gf = __bfloat1622float2(g2[j]);
        const float2 uf = __bfloat1622float2(u2[j]);
        const float2 xf = __bfloat1622float2(x2[j]);
        ag = fmaf(gf.x, xf.x, ag);  ag = fmaf(gf.y, xf.y, ag);
        au = fmaf(uf.x, xf.x, au);  au = fmaf(uf.y, xf.y, au);
    }

    // warp 内归约（两个值一起）
    #pragma unroll
    for (int o = 16; o; o >>= 1) {
        ag += __shfl_down_sync(0xffffffffu, ag, o);
        au += __shfl_down_sync(0xffffffffu, au, o);
    }
    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) { s_red[0][warp] = ag; s_red[1][warp] = au; }
    __syncthreads();

    if (tid == 0) {
        float g = 0.f, u = 0.f;
        #pragma unroll
        for (int i = 0; i < THREADS / 32; ++i) { g += s_red[0][i]; u += s_red[1][i]; }

        const __nv_bfloat16 gb = __float2bfloat16(g);
        const float gf = __bfloat162float(gb);
        const float sig = 1.f / (1.f + __expf(-gf));
        const __nv_bfloat16 ab = __float2bfloat16(gf * sig);   // SiLU=x*sigmoid(x)
        act[n] = __hmul(ab, __float2bfloat16(u));              // ⊙ up
    }
    }


template <int K = 3072, int THREADS = 384>
__global__ void down_residual(//down和res的融合算子
    const __nv_bfloat16* __restrict__ act,   // [3072]
    const __nv_bfloat16* __restrict__ Wd,    // [1024,3072]
    const __nv_bfloat16* __restrict__ h1,    // [1024] 残差
    __nv_bfloat16* __restrict__ out)         // [1024]
{
    const int n = blockIdx.x;                // 0..1023
    const int tid = threadIdx.x;
    constexpr int VEC = 8;
    static_assert(K == THREADS * VEC);

    __shared__ float s_red[THREADS / 32];
    const int off = tid * VEC;

    const float4 a4 = *reinterpret_cast<const float4*>(act + off);
    const float4 w4 = *reinterpret_cast<const float4*>(Wd + (long)n * K + off);

    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a4);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);

    float acc = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 af = __bfloat1622float2(a2[j]);
        const float2 wf = __bfloat1622float2(w2[j]);
        acc = fmaf(af.x, wf.x, acc);
        acc = fmaf(af.y, wf.y, acc);
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);

    const int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < THREADS / 32; ++i) s += s_red[i];
        out[n] = __hadd(h1[n], __float2bfloat16(s));    // 残差也在这里加
    }
}




