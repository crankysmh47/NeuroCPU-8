#include "cpu.h"
#include <string.h>

#define BIT(c) (1u << (c))
enum { NUMBER = VOCAB, VAR_A, VAR_B, SET, TO, THEN, FOR, MY, HOMEWORK,
       PLEASE, MAKE, PROGRAM, THAT, I, NEED, UNKNOWN };
typedef struct { uint8_t token; int16_t value; } Operand;
typedef struct { const char *next; Operand word; Status error; } Parser;
typedef struct { uint8_t tokens[4], allowed; Operand operands[2]; } Clause;

Status decimal(const char *text, size_t length, int16_t *value)
{
    if (!length) return VALUE;
    bool negative = *text == '-';
    if (negative) { ++text; --length; }
    if (!length) return VALUE;
    uint16_t magnitude = 0;
    uint16_t limit = negative ? 32768u : 32767u;
    while (length--) {
        if (*text < '0' || *text > '9') return VALUE;
        uint8_t digit = (uint8_t)(*text++ - '0');
        if (magnitude > (limit - digit) / 10u) return OVERFLOW;
        magnitude = magnitude * 10u + digit;
    }
    *value = negative ? (int16_t)(-(int32_t)magnitude) : (int16_t)magnitude;
    return OK;
}

static const char grammar[][9] FLASH = {
    "a", "b", "set", "to", "then", "for", "my", "homework",
    "please", "make", "program", "that", "i", "need"
};
static const struct { char word[11]; uint8_t token; } plurals[] FLASH = {
    {"adds",T_ADD}, {"subtracts",T_SUBTRACT}, {"multiplies",T_MULTIPLY},
    {"divides",T_DIVIDE}, {"doubles",T_DOUBLE}
};

#ifdef __AVR__
#define READ(p) pgm_read_byte(p)
#else
#define READ(p) (*(p))
#endif

static char lower(char c)
{
    return c >= 'A' && c <= 'Z' ? (char)(c + ('a' - 'A')) : c;
}

static bool match(const char *source, uint8_t length, const char *word)
{
    for (uint8_t i = 0; i < length; ++i) {
        char c = READ(word + i);
        if (!c || c != lower(source[i])) return false;
    }
    return !READ(word + length);
}

static void advance(Parser *p)
{
    while (*p->next == ' ' || *p->next == ',') ++p->next;
    const char *start = p->next;
    p->word = (Operand){T_PAD, 0};
    if (!*start) return;
    if (*start == '.' || *start == '!' || *start == '?') {
        ++p->next;
        while (*p->next == ' ') ++p->next;
        if (*p->next) p->word.token = UNKNOWN;
        return;
    }
    while (*p->next && !strchr(" ,.!?", *p->next)) ++p->next;
    uint8_t length = (uint8_t)(p->next - start);
    p->word.token = UNKNOWN;
    if (*start == '-' || (*start >= '0' && *start <= '9')) {
        Status status = decimal(start, length, &p->word.value);
        if (status == OK) p->word.token = NUMBER;
        if (status == OVERFLOW) p->error = status;
        return;
    }
    for (uint8_t i = 1; i < VOCAB; ++i) {
        if (i != T_N && match(start, length, vocabulary[i])) {
            p->word.token = i;
            return;
        }
    }
    for (uint8_t i = 0; i < sizeof grammar / sizeof grammar[0]; ++i) {
        if (match(start, length, grammar[i])) {
            p->word.token = VAR_A + i;
            return;
        }
    }
    for (uint8_t i = 0; i < sizeof plurals / sizeof plurals[0]; ++i) {
        if (match(start, length, plurals[i].word)) {
            p->word.token = READ(&plurals[i].token);
            return;
        }
    }
}

static bool take(Parser *p, uint8_t token)
{
    if (p->word.token != token) return false;
    advance(p);
    return true;
}

static bool operand(Parser *p, Clause *clause, uint8_t position, uint8_t index,
                    uint8_t initialized)
{
    uint8_t token = p->word.token;
    if (token == VAR_A || token == VAR_B) {
        if (!(initialized & BIT(token - VAR_A))) {
            p->error = initialized & 4u ? SYNTAX : UNSET;
            return false;
        }
    } else if (token != NUMBER) return false;
    clause->operands[index] = p->word;
    clause->tokens[position] = T_N;
    advance(p);
    return true;
}

static bool verb(uint8_t token)
{
    return token == T_ADD || token == T_SUBTRACT || token == T_MULTIPLY || token == T_DIVIDE;
}

static bool first(Parser *p, Clause *c, bool program, uint8_t initialized)
{
    uint8_t token = p->word.token;
    c->allowed = BIT(C_ADD) | BIT(C_SUB) | BIT(C_MUL) | BIT(C_DIV);
    if (verb(token)) {
        c->tokens[0] = token;
        advance(p);
        if (program) {
            c->tokens[1] = T_TWO;
            c->tokens[2] = T_NUMBERS;
            c->operands[0].token = VAR_A;
            c->operands[1].token = VAR_B;
            return take(p, T_TWO) && take(p, T_NUMBERS);
        }
        uint8_t link = token == T_ADD ? T_AND : token == T_SUBTRACT ? T_FROM : T_BY;
        c->tokens[2] = link;
        if (link == T_FROM) c->allowed |= BIT(C_RSUB);
        return operand(p,c,1,0,initialized) && take(p,link) &&
               operand(p,c,3,1,initialized);
    }
    if (program || !operand(p,c,0,0,initialized)) return false;
    token = p->word.token;
    if (token != T_PLUS && token != T_MINUS && token != T_TIMES &&
        token != T_OVER && token != T_MOD) return false;
    c->allowed |= BIT(C_MOD);
    c->tokens[1] = token;
    advance(p);
    return operand(p,c,2,1,initialized);
}

static bool continuation(Parser *p, Clause *c, uint8_t initialized)
{
    if (take(p,T_AND)) take(p,THEN);
    else if (!take(p,THEN)) return false;
    uint8_t token = p->word.token;
    c->tokens[0] = token;
    advance(p);
    if (token == T_DOUBLE) {
        c->allowed = BIT(C_DOUBLE);
        c->tokens[1] = T_THE;
        c->tokens[2] = T_RESULT;
        c->operands[1] = (Operand){NUMBER,2};
        return take(p,T_THE) && take(p,T_RESULT);
    }
    c->allowed = BIT(C_ADD) | BIT(C_SUB) | BIT(C_MOD) | BIT(C_MUL) | BIT(C_DIV);
    if (token == T_MULTIPLY || token == T_DIVIDE) {
        c->tokens[1] = T_BY;
        return take(p,T_BY) && operand(p,c,2,1,initialized);
    }
    return (token == T_ADD || token == T_SUBTRACT || token == T_MOD)
           && operand(p,c,1,1,initialized);
}

static void emit(Program *p, uint8_t opcode, int16_t value)
{
    uint16_t bits = (uint16_t)value;
    p->bytes[p->length++] = opcode;
    p->bytes[p->length++] = (uint8_t)bits;
    p->bytes[p->length++] = (uint8_t)(bits >> 8);
}

static void emit_operand(Program *p, uint8_t opcode, Operand op)
{
    if (op.token == NUMBER) emit(p, opcode, op.value);
    else emit(p, opcode + SLOT, op.token - VAR_A);
}

#ifdef NEURO_V31
#define compile compile_legacy
#endif
Status compile(const char *line, Program *program, bool *reusable, uint32_t *calls)
{
    size_t length = 0;
    while (length < 96 && line[length]) ++length;
    if (length == 96) return FULL;
    Parser p = {.next = line};
    Clause clauses[3] = {0};
    uint8_t count = 1, initialized = 0;
    program->length = 0;
    advance(&p);
    bool polite = take(&p,PLEASE);
    if (take(&p,FOR) && !(take(&p,MY) && take(&p,HOMEWORK))) return SYNTAX;
    if (!polite) take(&p,PLEASE);
    bool request = p.word.token == MAKE || p.word.token == I;
    if (request) {
        if (!take(&p,MAKE) && !(take(&p,I) && take(&p,NEED))) return SYNTAX;
        if (!(take(&p,VAR_A) && take(&p,PROGRAM) && take(&p,THAT))) return SYNTAX;
        emit(program,IN,0);
        emit(program,IN,1);
    } else {
        while (take(&p,SET)) {
            uint8_t slot = p.word.token - VAR_A;
            if (slot > 1 || (initialized & BIT(slot))) return SYNTAX;
            advance(&p);
            if (!take(&p,TO) || p.word.token != NUMBER) return p.error ? p.error : SYNTAX;
            emit(program,LOAD,p.word.value);
            emit(program,STORE,slot);
            initialized |= BIT(slot);
            advance(&p);
            if (!take(&p,THEN)) return SYNTAX;
        }
    }
    if (!first(&p,&clauses[0],request,initialized)) return p.error ? p.error : SYNTAX;
    while (p.word.token) {
        if (count == 3 || !continuation(&p,&clauses[count],request ? 4u : initialized))
            return p.error ? p.error : SYNTAX;
        ++count;
    }
    if (p.error) return p.error;
    static const uint8_t opcodes[] FLASH = {ADD,SUB,SUB,MUL,DIV,MOD,MUL};
    for (uint8_t i = 0; i < count; ++i) {
        Clause *c = &clauses[i];
        int32_t scores[CLASSES];
        infer(c->tokens,scores);
        ++*calls;
        uint8_t best = 0;
        bool tie = false;
        for (uint8_t j = 1; j < CLASSES; ++j) {
            if (scores[j] > scores[best]) { best = j; tie = false; }
            else if (scores[j] == scores[best]) tie = true;
        }
        if (tie || !(c->allowed & BIT(best))) return SYNTAX;
        bool reverse = best == C_RSUB;
        if (!i) emit_operand(program,LOAD,c->operands[reverse]);
        emit_operand(program,READ(&opcodes[best]),c->operands[!reverse]);
    }
    emit(program,OUT,0);
    emit(program,HALT,0);
    *reusable = request;
    return verify(program) ? OK : BAD_CODE;
}
#ifdef NEURO_V31
#undef compile
Status compile_expanded(const char *,Program *,bool *,uint32_t *);
Status compile(const char *line,Program *program,bool *reusable,uint32_t *calls)
{
    Status status=compile_legacy(line,program,reusable,calls);
    return status==SYNTAX ? compile_expanded(line,program,reusable,calls) : status;
}
#endif
