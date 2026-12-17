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
    uint8_t ids[24], n, arity, slots;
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

/* "and" separates clauses only after the left side is complete.
   This keeps the conjunction inside "add x and y" intact. */
static bool clause(const char **input, Clause31 *c, const uint8_t *patterns, uint8_t bound)
{
    const char *p=*input;
    c->n=1;
    c->ids[0]=1;
    c->arity=0;
    c->slots=0;
    while (*p) {
        const char *boundary_copy=p;
        if (boundary(&boundary_copy)) break;
        if (prefix(&boundary_copy,PREFIX("and")) && known(c,patterns)) break;
        const char *end=p;
        while (*end && *end!=' ') end++;
        uint8_t len=(uint8_t)(end-p);
        if (c->n==sizeof c->ids) return false;
        uint8_t slot=(uint8_t)(lower31(*p)-'a');
        // Preserve the article in "scale x by a factor of y".
        const char *next=skip(end);
        bool article=slot==0 && prefix(&next,PREFIX("factor of"));
        if (bound && len==1 && slot<2 && !article) {
            if (!(bound & (1u<<slot)) || c->arity==2) return false;
            c->values[c->arity]=slot;
            c->slots|=1u<<c->arity;
            c->ids[c->n++]=4+c->arity++;
        } else if (*p=='-' || (*p>='0' && *p<='9')) {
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
    return c->n>1 && known(c,patterns);
}

static void emit31(Program *p,uint8_t op,int16_t value)
{
    p->bytes[p->length++]=op;
    p->bytes[p->length++]=(uint8_t)value;
    p->bytes[p->length++]=(uint8_t)((uint16_t)value>>8);
}

static void operand31(Program *p, const Clause31 *c, uint8_t op, uint8_t i)
{
    emit31(p,op+((c->slots & (1u<<i)) ? SLOT : 0),c->values[i]);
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
    bool polite=prefix(&p,PREFIX("please"));
    if (prefix(&p,PREFIX("for my homework")) && !polite) (void)prefix(&p,PREFIX("please"));
    (void)(prefix(&p,PREFIX("calculate")) || prefix(&p,PREFIX("could you find")) ||
           prefix(&p,PREFIX("what is")) || prefix(&p,PREFIX("help me calculate")));
    bool request=prefix(&p,PREFIX("make a program that")) || prefix(&p,PREFIX("create a program that")) ||
                 prefix(&p,PREFIX("write a program that")) || prefix(&p,PREFIX("i need a program that"));
    program->length=0;
    uint8_t bound=0;
    while (!request && prefix(&p,PREFIX("set"))) {
        uint8_t slot=(uint8_t)(lower31(*p)-'a');
        if (slot>1 || p[1]!=' ' || (bound & (1u<<slot))) return SYNTAX;
        p=skip(p+1);
        if (!prefix(&p,PREFIX("to"))) return SYNTAX;
        const char *start=p;
        while (*p && *p!=' ') ++p;
        int16_t value;
        Status status=decimal(start,p-start,&value);
        if (status!=OK) return status==OVERFLOW ? OVERFLOW : SYNTAX;
        p=skip(p);
        if (!prefix(&p,PREFIX("then"))) return SYNTAX;
        emit31(program,LOAD,value);
        emit31(program,STORE,slot);
        bound|=1u<<slot;
    }
    Clause31 clauses[3];
    uint8_t count=0;
    const uint8_t *patterns=request ? reusable_forms : guarded_forms;
    for (;;) {
        if (count==3 || !clause(&p,&clauses[count],patterns,bound)) return SYNTAX;
        count++;
        if (!*p) break;
        if (!boundary(&p) && !prefix(&p,PREFIX("and"))) return SYNTAX;
        patterns=follow;
    }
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
            else operand31(program,c,LOAD,reverse);
        }
        if (binary) {
            if (!i && request) emit31(program,ADD+SLOT+op,!reverse);
            else operand31(program,c,ADD+op,i ? 0 : !reverse);
        } else emit31(program,op==7 ? DIV : MUL,op==6 ? 3 : 2);
    }
    emit31(program,OUT,0);
    emit31(program,HALT,0);
    if (!verify(program)) return BAD_CODE;
    *reusable=request;
    return OK;
}
