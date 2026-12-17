#include "cpu.h"
#include "target_cases.h"
#ifdef NEURO_V31
#include "target_v31.h"
#endif
#include <avr/io.h>
#include <string.h>

static bool test(void)
{
    char line[96];
    Program p;
    uint32_t calls = 0;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
        const TestCase *c = &cases[i];
        strcpy_P(line,(const char *)pgm_read_ptr(&c->line));
        bool reusable;
        if (compile(line,&p,&reusable,&calls) || reusable) return false;
        uint8_t count = pgm_read_byte(&c->length);
        const uint8_t *code = pgm_read_ptr(&c->code);
        if (count != p.length || memcmp_P(p.bytes,code,count)) return false;
        VM vm = {0};
        if (vm_run(&vm,&p) != pgm_read_byte(&c->status)) return false;
        if (pgm_read_byte(&c->status) == DONE &&
            vm.output != (int16_t)pgm_read_word(&c->value)) return false;
    }
#ifdef NEURO_V31
    for (size_t i=0;i<sizeof expanded_cases/sizeof expanded_cases[0];i++) {
        const void *expected=expanded_cases[i].code;
        strcpy_P(line,expanded_cases[i].line);
        bool reusable;
        uint32_t before=calls;
        if (compile(line,&p,&reusable,&calls) || reusable || calls==before) return false;
        uint8_t n=pgm_read_byte(&expanded_cases[i].n);
        if (p.length!=n || memcmp_P(p.bytes,expected,n)) return false;
        VM vm={0};
        uint8_t status=vm_run(&vm,&p);
        if (status!=pgm_read_byte(&expanded_cases[i].s) ||
                (status==DONE && vm.output!=(int16_t)pgm_read_word(&expanded_cases[i].value))) return false;
    }
#endif
    return true;
}

int main(void)
{
    UBRR0 = 103;
    UCSR0C = _BV(UCSZ01) | _BV(UCSZ00);
    UCSR0B = _BV(TXEN0);
    const char *text = test() ? PSTR("AVR CASES PASS\n") : PSTR("AVR CASES FAIL\n");
    char value;
    while ((value = (char)pgm_read_byte(text++))) {
        while (!(UCSR0A & _BV(UDRE0))) {}
        UDR0 = value;
    }
    for (;;) {}
}
