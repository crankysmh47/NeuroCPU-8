#include "cpu.h"
#include <string.h>
#include "grammar.h"

#ifdef __AVR__
#define READ(p) pgm_read_byte(p)
#define WORD(p) pgm_read_word(p)
#define PREFIX(s) PSTR(s)
#else
#define READ(p) (*(p))
#define WORD(p) (*(p))
#define PREFIX(s) (s)
#endif

extern int32_t infer_ids(const uint8_t *ids,uint8_t n,int32_t raw[12]);

typedef struct {
    uint8_t ids[24], n, arity;
    int16_t values[2];
} Clause31;

static char lower31(char c)
{
    return c>='A' && c<='Z' ? c+'a'-'A' : c;
}

static const char *skip(const char *p)
{
    while (*p==' ') p++;
    return p;
}

/* Match a reserved wrapper at a word boundary. */
static bool prefix(const char **in,const char *word)
{
    const char *s=*in;
    char c;
    while ((c=(char)READ(word++))) {
        if (lower31(*s)!=c) return false;
        if (c==' ') s=skip(s);
        else s++;
    }
    if (*s && *s!=' ') return false;
    *in=skip(s);
    return true;
}

static int16_t lookup(const char *s,uint8_t n)
{
    for (uint8_t i=0;i<sizeof lex_ids;i++) {
        const char *word=lexicon+WORD(&lex_offsets[i]);
        uint8_t j=0;
        while (j<n && READ(word+j) && lower31(s[j])==(char)READ(word+j)) j++;
        if (j==n && !READ(word+j)) return READ(&lex_ids[i]);
    }
    return -1;
}

static bool known(const Clause31 *c,const uint8_t *patterns)
{
    uint8_t n;
    while ((n=READ(patterns++))) {
        if (n==c->n-1) {
            uint8_t i=0;
            while (i<n && READ(patterns+i)==c->ids[i+1]) i++;
            if (i==n) return true;
        }
        patterns+=n;
    }
    return false;
}

static bool boundary(const char **p)
{
    return prefix(p,PREFIX("then")) || prefix(p,PREFIX("and then"));
}

static bool implicit_tail(const char *p)
{
    const char *a=p;
    if (!prefix(&a,PREFIX("and"))) return false;
    return prefix(&a,PREFIX("double")) || prefix(&a,PREFIX("doubles")) ||
           prefix(&a,PREFIX("triple")) || prefix(&a,PREFIX("triples")) ||
           prefix(&a,PREFIX("halve")) || prefix(&a,PREFIX("halves"));
}

static bool clause(const char **input,Clause31 *c)
{
    const char *p=*input;
    c->n=1;
    c->ids[0]=1;
    c->arity=0;
    while (*p) {
        const char *boundary_copy=p;
        if (boundary(&boundary_copy) || implicit_tail(p)) break;
        const char *end=p;
        while (*end && *end!=' ') end++;
        uint8_t len=(uint8_t)(end-p);
        if (c->n==sizeof c->ids) return false;
        if (*p=='-' || (*p>='0' && *p<='9')) {
            if (c->arity==2 || decimal(p,len,&c->values[c->arity])!=OK) return false;
            c->ids[c->n++]=4+c->arity++;
        } else {
            int16_t token=lookup(p,len);
            if (token<0) return false;
            c->ids[c->n++]=(uint8_t)token;
        }
        p=skip(end);
    }
    *input=p;
    return c->n>1;
}

static void emit31(Program *p,uint8_t op,int16_t value)
{
    p->bytes[p->length++]=op;
    p->bytes[p->length++]=(uint8_t)value;
    p->bytes[p->length++]=(uint8_t)((uint16_t)value>>8);
}

static int8_t select_op(const Clause31 *c,bool *reverse,uint32_t *calls)
{
    int32_t raw[12];
    infer_ids(c->ids,c->n,raw);
    ++*calls;
    uint8_t op=0;
    bool tie=false;
    for (uint8_t k=1;k<8;k++) {
        if (raw[k]>raw[op]) { op=k;tie=false; }
        else if (raw[k]==raw[op]) tie=true;
    }
    if (tie || raw[11]-raw[10]<=WORD(language_cut)) return -1;
    for (uint8_t k=0;k<8;k++)
        if (k!=op && raw[op]-raw[k]<=WORD(language_cut+1)) return -1;
    bool directed=op==1 || op==3 || op==4;
    if (directed) {
        int32_t margin=raw[9]-raw[8];
        if (margin<0) margin=-margin;
        if (margin<=WORD(language_cut+2)) return -1;
    }
    *reverse=directed && raw[9]>raw[8];
    return op;
}

Status compile_expanded(const char *text,Program *program,bool *reusable,uint32_t *calls)
{
    size_t size=0;
    while (size<96 && text[size]) size++;
    if (size==96) return FULL;
    const char *p=skip(text);
    (void)(prefix(&p,PREFIX("please calculate")) || prefix(&p,PREFIX("for my homework")) ||
           prefix(&p,PREFIX("could you find")) || prefix(&p,PREFIX("what is")) ||
           prefix(&p,PREFIX("help me calculate")));
    bool request=prefix(&p,PREFIX("make a program that")) || prefix(&p,PREFIX("create a program that")) ||
                 prefix(&p,PREFIX("write a program that")) || prefix(&p,PREFIX("i need a program that"));
    Clause31 clauses[3];
    uint8_t count=0;
    for (;;) {
        if (count==3 || !clause(&p,&clauses[count])) return SYNTAX;
        const uint8_t *initial=
#ifdef NEURO_V31_WIDE
            forms;
#else
            guarded_forms;
#endif
        if (!known(&clauses[count],count ? follow : (request ? reusable_forms : initial))) return SYNTAX;
        count++;
        if (!*p) break;
        if (!boundary(&p) && !(implicit_tail(p) && prefix(&p,PREFIX("and")))) return SYNTAX;
    }
    program->length=0;
    if (request) { emit31(program,IN,0);emit31(program,IN,1); }
    for (uint8_t i=0;i<count;i++) {
        Clause31 *c=&clauses[i];
        bool reverse=false;
        int8_t op=select_op(c,&reverse,calls);
        bool binary=op>=0 && op<=4;
        if (op<0 || (i && reverse) || c->arity!=(i ? (binary ? 1 : 0) :
                (request ? 0 : (binary ? 2 : 1))) || (!i && request && !binary)) return SYNTAX;
        if (!i) {
            if (request) emit31(program,LOAD+SLOT,reverse);
            else emit31(program,LOAD,c->values[reverse]);
        }
        if (binary) {
            if (!i && request) emit31(program,ADD+SLOT+op,!reverse);
            else emit31(program,ADD+op,c->values[i ? 0 : !reverse]);
        } else emit31(program,op==7 ? DIV : MUL,op==6 ? 3 : 2);
    }
    emit31(program,OUT,0);
    emit31(program,HALT,0);
    if (!verify(program)) return BAD_CODE;
    *reusable=request;
    return OK;
}
