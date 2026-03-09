//
// Created by 付聪 on 2017/6/21.
// Modified  by 陈萌 on 2024/4/30.
//

#ifndef EFANNA2E_DISTANCE_H
#define EFANNA2E_DISTANCE_H

// #include <immintrin.h>
// #include <x86intrin.h>

#include <arm_sve.h> 

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
  #include <immintrin.h>
  #include <x86intrin.h>
#else
  
    // SIMDE_ENABLE_NATIVE_ALIASES
    #ifndef SIMDE_ENABLE_NATIVE_ALIASES
    #define SIMDE_ENABLE_NATIVE_ALIASES
    #endif  
    #ifndef SIMDE_X86_SSE_ENABLE_NATIVE_ALIASES
    #define SIMDE_X86_SSE_ENABLE_NATIVE_ALIASES
    #endif
   

    #include "simde/x86/sse2.h"
    #include "simde/x86/sse4.1.h"
    #include "simde/x86/avx.h"
    #include "simde/x86/avx2.h"
    #include "simde/x86/fma.h"
  
    #include "simde/x86/avx512.h"
  
#endif

#define __AVX__ 1

#include <iostream>

namespace efanna2e {
enum Metric { L2 = 0, INNER_PRODUCT = 1, FAST_L2 = 2, PQ = 3, COSINE = 4 };
class Distance {
   public:
    virtual float compare(const float *a, const float *b, unsigned length) const = 0;
    virtual ~Distance() {}
};

class DistanceL2 : public Distance {
    static inline __m128 masked_read(int d, const float *x) {
        // assert(0 <= d && d < 4);
        __attribute__((__aligned__(16))) float buf[4] = {0, 0, 0, 0};
        switch (d) {
            case 3:
                buf[2] = x[2];
            case 2:
                buf[1] = x[1];
            case 1:
                buf[0] = x[0];
        }
        return _mm_load_ps(buf);
        // cannot use AVX2 _mm_mask_set1_epi32
    }

   public:
    float compare(const float *x, const float *y, unsigned d) const {
        __m512 msum0 = _mm512_setzero_ps();

        while (d >= 16) {
            __m512 mx = _mm512_loadu_ps(x);
            x += 16;
            __m512 my = _mm512_loadu_ps(y);
            y += 16;
            const __m512 a_m_b1 = mx - my;
            msum0 += a_m_b1 * a_m_b1;
            d -= 16;
        }

        __m256 msum1 = _mm512_extractf32x8_ps(msum0, 1);
        msum1 += _mm512_extractf32x8_ps(msum0, 0);

        if (d >= 8) {
            __m256 mx = _mm256_loadu_ps(x);
            x += 8;
            __m256 my = _mm256_loadu_ps(y);
            y += 8;
            const __m256 a_m_b1 = mx - my;
            msum1 += a_m_b1 * a_m_b1;
            d -= 8;
        }

        __m128 msum2 = _mm256_extractf128_ps(msum1, 1);
        msum2 += _mm256_extractf128_ps(msum1, 0);

        if (d >= 4) {
            __m128 mx = _mm_loadu_ps(x);
            x += 4;
            __m128 my = _mm_loadu_ps(y);
            y += 4;
            const __m128 a_m_b1 = mx - my;
            msum2 += a_m_b1 * a_m_b1;
            d -= 4;
        }

        if (d > 0) {
            __m128 mx = masked_read(d, x);
            __m128 my = masked_read(d, y);
            __m128 a_m_b1 = mx - my;
            msum2 += a_m_b1 * a_m_b1;
        }

        msum2 = _mm_hadd_ps(msum2, msum2);
        msum2 = _mm_hadd_ps(msum2, msum2);
        return _mm_cvtss_f32(msum2);
        // return result;
    }
};

class DistanceInnerProduct : public Distance {
public:
    static inline __m128 masked_read(int d, const float *x) {
        // assert(0 <= d && d < 4);
        __attribute__((__aligned__(16))) float buf[4] = {0, 0, 0, 0};
        switch (d) {
            case 3:
                buf[2] = x[2];
            case 2:
                buf[1] = x[1];
            case 1:
                buf[0] = x[0];
        }
        return _mm_load_ps(buf);
        // cannot use AVX2 _mm_mask_set1_epi32
    }

    static inline svfloat32_t sve_masked_read(unsigned d, const float *x) {
        if (d == 0) return svdup_f32(0.0f);
        
        svbool_t pg = svwhilelt_b32(0u, d);
        
        float temp[16] = {0}; 
        for (unsigned i = 0; i < d; i++) {
            temp[i] = x[i];
        }
        
        return svld1_f32(pg, temp);
    }

    float compare(const float *a, const float *b, unsigned size) const {
        // ========== SVE版本 ==========
#ifdef __ARM_FEATURE_SVE
        return sve_compare_optimized(a, b, size);
#else
        float result = 0.0f; 

#ifdef __GNUC__
#ifdef __AVX__
#define AVX_DOT(addr1, addr2, dest, tmp1, tmp2) \
    tmp1 = _mm256_load_ps(addr1);               \
    tmp2 = _mm256_load_ps(addr2);               \
    tmp1 = _mm256_mul_ps(tmp1, tmp2);           \
    dest = _mm256_add_ps(dest, tmp1);

#else
#ifdef __SSE2__
#define SSE_DOT(addr1, addr2, dest, tmp1, tmp2) \
    tmp1 = _mm_loadu_ps(addr1);              \
    tmp2 = _mm_loadu_ps(addr2);              \
    tmp1 = _mm_mul_ps(tmp1, tmp2);           \
    dest = _mm_add_ps(dest, tmp1);
        __m128 sum;
        __m128 l0, l1, l2, l3;
        __m128 r0, r1, r2, r3;
        unsigned D = (size + 3) & ~3U;
        unsigned DR = D % 16;
        unsigned DD = D - DR;
        const float *l = a;
        const float *r = b;
        const float *e_l = l + DD;
        const float *e_r = r + DD;
        float unpack[4] __attribute__((aligned(16))) = {0, 0, 0, 0};

        sum = _mm_load_ps(unpack);
        switch (DR) {
            case 12:
                SSE_DOT(e_l + 8, e_r + 8, sum, l2, r2);
            case 8:
                SSE_DOT(e_l + 4, e_r + 4, sum, l1, r1);
            case 4:
                SSE_DOT(e_l, e_r, sum, l0, r0);
            default:
                break;
        }
        for (unsigned i = 0; i < DD; i += 16, l += 16, r += 16) {
            SSE_DOT(l, r, sum, l0, r0);
            SSE_DOT(l + 4, r + 4, sum, l1, r1);
            SSE_DOT(l + 8, r + 8, sum, l2, r2);
            SSE_DOT(l + 12, r + 12, sum, l3, r3);
        }
        _mm_storeu_ps(unpack, sum);
        result += unpack[0] + unpack[1] + unpack[2] + unpack[3];
#else

        float dot0, dot1, dot2, dot3;
        const float *last = a + size;
        const float *unroll_group = last - 3;

        /* Process 4 items with each loop for efficiency. */
        while (a < unroll_group) {
            dot0 = a[0] * b[0];
            dot1 = a[1] * b[1];
            dot2 = a[2] * b[2];
            dot3 = a[3] * b[3];
            result += dot0 + dot1 + dot2 + dot3;
            a += 4;
            b += 4;
        }
        /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
        while (a < last) {
            result += *a++ * *b++;
        }
#endif
#endif
#endif
        // using avx-512
        __m512 msum0 = _mm512_setzero_ps();

        while (size >= 16) {
            __m512 mx = _mm512_loadu_ps(a);
            a += 16;
            __m512 my = _mm512_loadu_ps(b);
            b += 16;
            msum0 = _mm512_add_ps(msum0, _mm512_mul_ps(mx, my));
            size -= 16;
        }

        __m256 msum1 = _mm512_extractf32x8_ps(msum0, 1);
        msum1 += _mm512_extractf32x8_ps(msum0, 0);

        if (size >= 8) {
            __m256 mx = _mm256_loadu_ps(a);
            a += 8;
            __m256 my = _mm256_loadu_ps(b);
            b += 8;
            msum1 = _mm256_add_ps(msum1, _mm256_mul_ps(mx, my));
            size -= 8;
        }

        __m128 msum2 = _mm256_extractf128_ps(msum1, 1);
        msum2 += _mm256_extractf128_ps(msum1, 0);

        if (size >= 4) {
            __m128 mx = _mm_loadu_ps(a);
            a += 4;
            __m128 my = _mm_loadu_ps(b);
            b += 4;
            msum2 = _mm_add_ps(msum2, _mm_mul_ps(mx, my));
            size -= 4;
        }

        if (size > 0) {
            __m128 mx = masked_read(size, a);
            __m128 my = masked_read(size, b);
            msum2 = _mm_add_ps(msum2, _mm_mul_ps(mx, my));
        }

        msum2 = _mm_hadd_ps(msum2, msum2);
        msum2 = _mm_hadd_ps(msum2, msum2);
        return -1.0 * _mm_cvtss_f32(msum2);
#endif
    }

private:
#ifdef __ARM_FEATURE_SVE
    // 多个累加器和循环展开
    float sve_compare_optimized(const float *a, const float *b, unsigned size) const {
        unsigned vl = svcntw();
        
        svfloat32_t sum_vec0 = svdup_f32(0.0f);
        svfloat32_t sum_vec1 = svdup_f32(0.0f);
        svfloat32_t sum_vec2 = svdup_f32(0.0f);
        svfloat32_t sum_vec3 = svdup_f32(0.0f);
        
        unsigned i = 0;
        unsigned unroll_factor = 4; 
        
        // 创建真谓词用于完整向量
        svbool_t pg_all = svptrue_b32();
        
        // ========== 主循环：展开4次 ==========
        for (; i + vl * unroll_factor <= size; i += vl * unroll_factor) {
            // 加载和计算第一组
            svfloat32_t va0 = svld1_f32(pg_all, a + i);
            svfloat32_t vb0 = svld1_f32(pg_all, b + i);
            sum_vec0 = svmla_f32_m(pg_all, sum_vec0, va0, vb0);
            
            // 加载和计算第二组
            svfloat32_t va1 = svld1_f32(pg_all, a + i + vl);
            svfloat32_t vb1 = svld1_f32(pg_all, b + i + vl);
            sum_vec1 = svmla_f32_m(pg_all, sum_vec1, va1, vb1);
            
            // 加载和计算第三组
            svfloat32_t va2 = svld1_f32(pg_all, a + i + 2 * vl);
            svfloat32_t vb2 = svld1_f32(pg_all, b + i + 2 * vl);
            sum_vec2 = svmla_f32_m(pg_all, sum_vec2, va2, vb2);
            
            // 加载和计算第四组
            svfloat32_t va3 = svld1_f32(pg_all, a + i + 3 * vl);
            svfloat32_t vb3 = svld1_f32(pg_all, b + i + 3 * vl);
            sum_vec3 = svmla_f32_m(pg_all, sum_vec3, va3, vb3);
        }
        
        // ========== 处理剩余完整向量 ==========
        for (; i + vl <= size; i += vl) {
            svfloat32_t va = svld1_f32(pg_all, a + i);
            svfloat32_t vb = svld1_f32(pg_all, b + i);
            sum_vec0 = svmla_f32_m(pg_all, sum_vec0, va, vb);
        }
        
        // ========== 处理尾部元素 ==========
        if (i < size) {
            svbool_t pg_tail = svwhilelt_b32(i, size);
            
            svfloat32_t va_tail = svld1_f32(pg_tail, a + i);
            svfloat32_t vb_tail = svld1_f32(pg_tail, b + i);
            
            sum_vec0 = svmla_f32_m(pg_tail, sum_vec0, va_tail, vb_tail);
        }
        
        // ========== 合并所有累加器 ==========
        sum_vec0 = svadd_f32_m(pg_all, sum_vec0, sum_vec1);
        sum_vec2 = svadd_f32_m(pg_all, sum_vec2, sum_vec3);
        sum_vec0 = svadd_f32_m(pg_all, sum_vec0, sum_vec2);
        
        float sum = svaddv_f32(pg_all, sum_vec0);
        
        return -1.0 * sum;
    }

    float sve_compare_simple(const float *a, const float *b, unsigned size) const {
        unsigned vl = svcntw();
        svfloat32_t sum_vec = svdup_f32(0.0f);
        svbool_t pg_all = svptrue_b32();
        
        unsigned i = 0;
        
        // 主循环：处理完整向量
        for (; i + vl <= size; i += vl) {
            svfloat32_t va = svld1_f32(pg_all, a + i);
            svfloat32_t vb = svld1_f32(pg_all, b + i);
            sum_vec = svmla_f32_m(pg_all, sum_vec, va, vb);
        }
        
        // 处理尾部元素
        if (i < size) {
            svbool_t pg_tail = svwhilelt_b32(i, size);
            svfloat32_t va_tail = svld1_f32(pg_tail, a + i);
            svfloat32_t vb_tail = svld1_f32(pg_tail, b + i);
            sum_vec = svmla_f32_m(pg_tail, sum_vec, va_tail, vb_tail);
        }
        
        float sum = svaddv_f32(pg_all, sum_vec);
        return -1.0 * sum;
    }

    float sve_compare_large_vector(const float *a, const float *b, unsigned size) const {
        unsigned vl = svcntw();
        
        // 根据向量长度选择不同策略
        if (vl >= 16) {  // 大向量
            return sve_compare_with_prefetch(a, b, size);
        } else if (vl >= 8) {  // 中等向量
            return sve_compare_optimized(a, b, size);
        } else {  // 小向量
            return sve_compare_simple(a, b, size);
        }
    }

    float sve_compare_with_prefetch(const float *a, const float *b, unsigned size) const {
        unsigned vl = svcntw();
        svfloat32_t sum_vec0 = svdup_f32(0.0f);
        svfloat32_t sum_vec1 = svdup_f32(0.0f);
        
        svbool_t pg_all = svptrue_b32();
        unsigned i = 0;
        
        const int prefetch_distance = 4 * vl;
        
        for (; i + 2 * vl <= size; i += 2 * vl) {
            if (i + prefetch_distance < size) {
                __builtin_prefetch(a + i + prefetch_distance, 0, 3);
                __builtin_prefetch(b + i + prefetch_distance, 0, 3);
            }
            
            svfloat32_t va0 = svld1_f32(pg_all, a + i);
            svfloat32_t vb0 = svld1_f32(pg_all, b + i);
            sum_vec0 = svmla_f32_m(pg_all, sum_vec0, va0, vb0);
            
            svfloat32_t va1 = svld1_f32(pg_all, a + i + vl);
            svfloat32_t vb1 = svld1_f32(pg_all, b + i + vl);
            sum_vec1 = svmla_f32_m(pg_all, sum_vec1, va1, vb1);
        }
        
        for (; i + vl <= size; i += vl) {
            svfloat32_t va = svld1_f32(pg_all, a + i);
            svfloat32_t vb = svld1_f32(pg_all, b + i);
            sum_vec0 = svmla_f32_m(pg_all, sum_vec0, va, vb);
        }
        
        if (i < size) {
            svbool_t pg_tail = svwhilelt_b32(i, size);
            svfloat32_t va_tail = svld1_f32(pg_tail, a + i);
            svfloat32_t vb_tail = svld1_f32(pg_tail, b + i);
            sum_vec0 = svmla_f32_m(pg_tail, sum_vec0, va_tail, vb_tail);
        }
        
        sum_vec0 = svadd_f32_m(pg_all, sum_vec0, sum_vec1);
        
        float sum = svaddv_f32(pg_all, sum_vec0);
        return -1.0 * sum;
    }
#endif
};
class DistanceFastL2 : public DistanceInnerProduct {
   public:
    float norm(const float *a, unsigned size) const {
        float result = 0;
#ifdef __GNUC__
#ifdef __AVX__
#define AVX_L2NORM(addr, dest, tmp) \
    tmp = _mm256_loadu_ps(addr);    \
    tmp = _mm256_mul_ps(tmp, tmp);  \
    dest = _mm256_add_ps(dest, tmp);

        __m256 sum;
        __m256 l0, l1;
        unsigned D = (size + 7) & ~7U;
        unsigned DR = D % 16;
        unsigned DD = D - DR;
        const float *l = a;
        const float *e_l = l + DD;
        float unpack[8] __attribute__((aligned(32))) = {0, 0, 0, 0, 0, 0, 0, 0};

        sum = _mm256_loadu_ps(unpack);
        if (DR) {
            AVX_L2NORM(e_l, sum, l0);
        }
        for (unsigned i = 0; i < DD; i += 16, l += 16) {
            AVX_L2NORM(l, sum, l0);
            AVX_L2NORM(l + 8, sum, l1);
        }
        _mm256_storeu_ps(unpack, sum);
        result = unpack[0] + unpack[1] + unpack[2] + unpack[3] + unpack[4] + unpack[5] + unpack[6] + unpack[7];
#else
#ifdef __SSE2__
#define SSE_L2NORM(addr, dest, tmp) \
    tmp = _mm128_loadu_ps(addr);    \
    tmp = _mm128_mul_ps(tmp, tmp);  \
    dest = _mm128_add_ps(dest, tmp);

        __m128 sum;
        __m128 l0, l1, l2, l3;
        unsigned D = (size + 3) & ~3U;
        unsigned DR = D % 16;
        unsigned DD = D - DR;
        const float *l = a;
        const float *e_l = l + DD;
        float unpack[4] __attribute__((aligned(16))) = {0, 0, 0, 0};

        sum = _mm_load_ps(unpack);
        switch (DR) {
            case 12:
                SSE_L2NORM(e_l + 8, sum, l2);
            case 8:
                SSE_L2NORM(e_l + 4, sum, l1);
            case 4:
                SSE_L2NORM(e_l, sum, l0);
            default:
                break;
        }
        for (unsigned i = 0; i < DD; i += 16, l += 16) {
            SSE_L2NORM(l, sum, l0);
            SSE_L2NORM(l + 4, sum, l1);
            SSE_L2NORM(l + 8, sum, l2);
            SSE_L2NORM(l + 12, sum, l3);
        }
        _mm_storeu_ps(unpack, sum);
        result += unpack[0] + unpack[1] + unpack[2] + unpack[3];
#else
        float dot0, dot1, dot2, dot3;
        const float *last = a + size;
        const float *unroll_group = last - 3;

        /* Process 4 items with each loop for efficiency. */
        while (a < unroll_group) {
            dot0 = a[0] * a[0];
            dot1 = a[1] * a[1];
            dot2 = a[2] * a[2];
            dot3 = a[3] * a[3];
            result += dot0 + dot1 + dot2 + dot3;
            a += 4;
        }
        /* Process last 0-3 pixels.  Not needed for standard vector lengths. */
        while (a < last) {
            result += (*a) * (*a);
            a++;
        }
#endif
#endif
#endif
        return result;
    }
    using DistanceInnerProduct::compare;
    float compare(const float *a, const float *b, float norm, unsigned size) const {  // not implement
        float result = -2 * DistanceInnerProduct::compare(a, b, size);
        result += norm;
        return result;
    }
};
}  // namespace efanna2e

#endif  // EFANNA2E_DISTANCE_H
