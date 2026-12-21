/* Bounded fixed-grid coordinate updates. Row separability keeps scratch below one
   gradient matrix. The caller owns all buffers and checks shapes and dtypes. */
#include <math.h>
#include <stdint.h>
#include <stddef.h>

int64_t refine_codes(int rows, int cols, int passes, int bins, const int32_t *order,
                     const float *restrict gram, float *restrict grad,
                     const float *restrict scales, uint8_t *restrict codes) {
    if (rows < 1 || rows > 8192 || cols < 64 || cols > 4096 || cols % 64 ||
        passes < 1 || passes > 6 || (bins != 3 && bins != 7 && bins != 15)) return -1;
    for (int j=0; j<cols; ++j) {
        if (order[j]<0 || order[j]>=cols || !(gram[(size_t)j*cols+j]>0.f)) return -2;
    }
    int64_t count=0;
    for (int r=0; r<rows; ++r) {
        float *restrict g=grad+(size_t)r*cols;
        uint8_t *restrict row=codes+(size_t)r*cols;
        const float *restrict s=scales+(size_t)r*(cols/64);
        for (int pass=0; pass<passes; ++pass) {
            int changed=0;
            for (int k=0; k<cols; ++k) {
                const int j=order[(pass&1) ? cols-1-k : k];
                const float *restrict h=gram+(size_t)j*cols;
                const double step=s[j/64];
                const double first=g[j];
                if (row[j]>bins || !isfinite(first) || !isfinite(step)) return -3;
                if (step==0 || fabs(first)<=0.5*fabs(step)*h[j]) continue;
                const double ideal=row[j]+(first/h[j])/step;
                const int next=(ideal<=0 ? 0 : ideal>=bins ? bins : (int)floor(ideal+0.5));
                if (next==row[j]) continue;
                const double delta=(next-row[j])*step;
                if (!(delta*(2.0*first-delta*h[j])>0)) continue;
                row[j]=(uint8_t)next;
                const float shift=(float)delta;
                for (int i=0; i<cols; ++i) g[i]-=shift*h[i];
                ++changed;
            }
            count+=changed;
            if (!changed) break;
        }
    }
    return count;
}
