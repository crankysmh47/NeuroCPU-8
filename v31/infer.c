#include "model.h"
#include "weights.h"

#ifdef __AVR__
#define READ(p) pgm_read_byte(p)
extern int32_t dot(const int8_t *a, const int8_t *w, uint8_t n);
#else
#define READ(p) (*(p))
static int32_t dot(const int8_t *a, const int8_t *w, uint8_t n)
{
    int32_t sum = 0;
    while (n--) sum += (int16_t)*a++ * *w++;
    return sum;
}
#endif

static int16_t nearest(int32_t x, uint16_t n)
{
    return x < 0 ? -(int16_t)((-x + n/2)/n) : (int16_t)((x + n/2)/n);
}

static int8_t sat(int16_t x)
{
    return x < -127 ? -127 : x > 127 ? 127 : (int8_t)x;
}

static uint16_t root(uint32_t x)
{
    uint32_t r = 0, b = 1UL << 22;
    while (b > x) b >>= 2;
    for (; b; b >>= 2) {
        if (x >= r+b) { x -= r+b; r = (r>>1)+b; }
        else r >>= 1;
    }
    return (uint16_t)r;
}

static void norm(int8_t x[DIM], const int8_t gains[DIM])
{
    uint32_t sum = 0;
    for (uint8_t i=0;i<DIM;i++) sum += (int16_t)x[i]*x[i];
    uint16_t den = root((sum/DIM+1)*256);
    for (uint8_t i=0;i<DIM;i++)
        x[i]=sat(nearest((int32_t)nearest((int32_t)x[i]*512,den)*(int8_t)READ(gains+i),32));
}

static void embed(int8_t x[DIM],uint8_t token,uint8_t pos)
{
    for (uint8_t i=0;i<DIM;i++)
        x[i]=sat((int8_t)READ(&w_emb[token][i])+(int8_t)READ(&w_pos[pos][i]));
}

static void project(int8_t *out,const int8_t *x,const int8_t *w,uint8_t in,uint8_t rows)
{
    while (rows--) {
        *out++=sat(nearest(dot(x,w,in),32));
        w+=in;
    }
}

int32_t infer_ids(const uint8_t *ids,uint8_t n,int32_t raw[12])
{
    int8_t x[DIM], q[DIM], ctx[DIM], row[HEAD];
    embed(x,ids[0],0);
    norm(x,w_g1);
    project(q,x,w_q[0],DIM,DIM);
    int32_t trace=0;
    for (uint8_t head=0;head<2;head++) {
        uint8_t offset=head*HEAD;
        int32_t logits[24], max=INT32_MIN, sums[HEAD]={0};
        uint16_t weights=0;
        for (uint8_t i=0;i<n;i++) {
            embed(x,ids[i],i);
            norm(x,w_g1);
            project(row,x,w_k[offset],DIM,HEAD);
            int32_t s=0;
            for (uint8_t j=0;j<HEAD;j++) s+=(int16_t)q[offset+j]*row[j];
            logits[i]=s;
            if (s>max) max=s;
        }
        for (uint8_t i=0;i<n;i++) {
            uint32_t distance=(uint32_t)(max-logits[i]+ATT_SCALE/2)/ATT_SCALE;
            uint8_t w=READ(w_exp+(distance<128 ? distance : 128));
            embed(x,ids[i],i);
            norm(x,w_g1);
            project(row,x,w_v[offset],DIM,HEAD);
            for (uint8_t j=0;j<HEAD;j++) sums[j]+=(int32_t)w*row[j];
            weights+=w;
            trace+=(uint16_t)w*(i+1+head*24);
        }
        for (uint8_t j=0;j<HEAD;j++) ctx[offset+j]=sat(nearest(sums[j],weights));
    }
    project(q,ctx,w_o[0],DIM,DIM);
    embed(x,ids[0],0);
    for (uint8_t i=0;i<DIM;i++) ctx[i]=x[i]=sat(x[i]+q[i]);
    norm(x,w_g2);
    int8_t hidden[FF];
    project(hidden,x,w_up[0],DIM,FF);
    for (uint8_t i=0;i<FF;i++) if (hidden[i]<0) hidden[i]=0;
    project(q,hidden,w_down[0],FF,DIM);
    for (uint8_t i=0;i<DIM;i++) {
        ctx[i]=sat(ctx[i]+q[i]);
        trace+=(int16_t)(i+1)*ctx[i];
    }
    for (uint8_t i=0;i<12;i++) raw[i]=dot(ctx,w_out[i],DIM);
    return trace;
}

int32_t infer_trace(const uint8_t tokens[4],int32_t scores[CLASSES])
{
    uint8_t ids[5]={1}, n=1, args=0;
    for (uint8_t i=0;i<4 && tokens[i];i++) {
        uint8_t token=tokens[i];
        ids[n++]=token==T_N ? (args++ ? 5 : 4) : READ(w_alias+token);
    }
    int32_t raw[12];
    int32_t trace=infer_ids(ids,n,raw);
    if (raw[11]<=raw[10]) {
        for (uint8_t i=0;i<CLASSES;i++) scores[i]=0;
        return trace;
    }
    int32_t dir=raw[9]-raw[8];
    scores[C_ADD]=raw[0];
    scores[C_SUB]=raw[1]-(dir>0 ? dir : 0);
    scores[C_RSUB]=raw[1]+(dir<0 ? dir : 0);
    scores[C_MUL]=raw[2];
    scores[C_DIV]=raw[3];
    scores[C_MOD]=raw[4];
    scores[C_DOUBLE]=raw[5];
    return trace;
}

void infer(const uint8_t tokens[4],int32_t scores[CLASSES])
{
    (void)infer_trace(tokens,scores);
}
