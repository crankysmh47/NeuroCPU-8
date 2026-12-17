#include "cpu.h"
#include <avr/io.h>
#include <avr/interrupt.h>
#include <util/atomic.h>
#include <util/delay.h>
#include <string.h>
#ifdef DIAGNOSTIC
#ifdef NEURO_V3
#ifdef NEURO_V31
#include "../v31/vectors.h"
#else
#include "../v3/vectors.h"
#endif
extern int32_t infer_trace(const uint8_t tokens[4], int32_t scores[CLASSES]);
#else
#include "vectors.h"
#endif
#endif

static volatile uint32_t tick;
ISR(TIMER1_COMPA_vect) { ++tick; }

static uint32_t milliseconds(void)
{
    uint32_t now;
    ATOMIC_BLOCK(ATOMIC_RESTORESTATE) { now = tick; }
    return now;
}

static void uart(char c)
{
    while (!(UCSR0A & _BV(UDRE0))) {}
    UDR0 = c;
}

static void uart_flash(const char *text)
{
    char c;
    while ((c = (char)pgm_read_byte(text++))) uart(c);
}

static void uart_hex(uint8_t byte)
{
    for (int8_t shift = 4; shift >= 0; shift -= 4) {
        uint8_t n = (byte >> shift) & 15;
        uart((char)(n < 10 ? '0' + n : 'A' + n - 10));
    }
}

void log_program(const Program *program)
{
    for (uint8_t i = 0; i < program->length; ++i) {
        uart_hex(program->bytes[i]);
        uart(i % 3 == 2 ? '\n' : ' ');
    }
}

void log_result(Status status, int16_t value)
{
    char buffer[7];
    if (status == DONE) {
        uart_flash(PSTR("RESULT "));
        for (const char *p = format_number(buffer,value); *p; ++p) uart(*p);
    } else {
        uart_flash(PSTR("ERROR "));
        uart_hex(status);
    }
    uart('\n');
}

static void lcd_nibble(uint8_t nibble, uint8_t rs)
{
    uint8_t port = (PORTD & 3u) | (nibble << 2) | rs;
    PORTD = port;
    PORTD = port | _BV(PD7);
    _delay_us(1);
    PORTD = port;
}

static void lcd_byte(uint8_t byte, uint8_t rs)
{
    lcd_nibble(byte >> 4,rs);
    lcd_nibble(byte & 15,rs);
    _delay_us(50);
}

static void lcd_init(void)
{
    PORTD &= 3u;
    DDRD |= 0xfc;
    _delay_ms(40);
    lcd_nibble(3,0);
    _delay_ms(5);
    lcd_nibble(3,0);
    _delay_us(150);
    lcd_nibble(3,0);
    _delay_us(150);
    lcd_nibble(2,0);
    _delay_us(150);
    lcd_byte(0x28,0);
    lcd_byte(0x08,0);
    lcd_byte(0x01,0);
    _delay_ms(2);
    lcd_byte(0x06,0);
    lcd_byte(0x0c,0);
}

static void lcd_address(uint8_t cell)
{
    lcd_byte((cell < 16 ? 0x80 : 0xc0) + (cell & 15),0);
}

static void lcd_refresh(const Display *display)
{
    static char previous[32];
    static uint8_t cursor = 32;
    bool changed = false;
    for (uint8_t i = 0; i < 32; ++i) {
        if (previous[i] == display->cells[i]) continue;
        lcd_address(i);
        lcd_byte(display->cells[i],_BV(PD6));
        previous[i] = display->cells[i];
        changed = true;
    }
    if (changed || cursor != display->cursor) {
        if (display->cursor < 32) lcd_address(display->cursor);
        if ((cursor < 32) != (display->cursor < 32))
            lcd_byte(display->cursor < 32 ? 0x0e : 0x0c,0);
        cursor = display->cursor;
    }
}

static uint8_t matrix(void)
{
    static const char layout[] FLASH = "123A456B789C*0#D";
    uint8_t found = 0;
    for (uint8_t row = 0; row < 4; ++row) {
        DDRB = (DDRB & 0xf0) | _BV(row);
        _delay_us(5);
        uint8_t columns = (uint8_t)~PINC & 15;
        for (uint8_t col = 0; col < 4; ++col) {
            if (!(columns & _BV(col))) continue;
            if (found) {
                DDRB &= 0xf0;
                return 255;
            }
            found = pgm_read_byte(&layout[4 * row + col]);
        }
    }
    DDRB &= 0xf0;
    return found;
}

#ifdef DIAGNOSTIC
static bool self_test(void)
{
    for (uint8_t i = 0; i < sizeof vectors / sizeof vectors[0]; ++i) {
        uint8_t tokens[4];
        int32_t scores[CLASSES];
        memcpy_P(tokens,vectors[i].tokens,sizeof tokens);
#ifdef NEURO_V3
        if ((uint32_t)infer_trace(tokens,scores) != pgm_read_dword(&vectors[i].trace)) return false;
#else
        infer(tokens,scores);
#endif
        for (uint8_t j = 0; j < CLASSES; ++j)
            if ((uint32_t)scores[j] != pgm_read_dword(&vectors[i].scores[j])) return false;
    }
    const Program p = {{LOAD,249,255,DIV,3,0,MUL,4,0,SUB,2,0,ADD,1,0,
                         MOD,5,0,OUT,0,0,HALT,0,0},24};
    VM vm = {0};
    return verify(&p) && vm_run(&vm,&p) == DONE && vm.acc == -4;
}
#endif

int main(void)
{
    static Keys keys;
    Display display;
    DDRC &= 0xf0;
    PORTC |= 15;
    DDRB &= 0xf0;
    PORTB &= 0xf0;
    UBRR0 = 103;
    UCSR0A = 0;
    UCSR0C = _BV(UCSZ01) | _BV(UCSZ00);
    UCSR0B = _BV(TXEN0);
    TCCR1A = 0;
    TCCR1B = _BV(WGM12) | _BV(CS11) | _BV(CS10);
    OCR1A = 249;
    TIMSK1 = _BV(OCIE1A);
    sei();
    lcd_init();
    uint32_t last_scan = 0;
#ifdef DIAGNOSTIC
    DDRB |= _BV(DDB5);
    uart_flash(PSTR("NeuroCPU-8 DIAGNOSTIC\n"));
    bool passed = self_test();
    uart_flash(passed ? PSTR("SELF TEST PASS\n") : PSTR("SELF TEST FAIL\n"));
    memcpy_P(display.cells,PSTR("NEUROCPU-8 DIAG "),16);
    memcpy_P(display.cells+16,passed ? PSTR("PASS KEY:       ") : PSTR("FAIL KEY:       "),16);
    display.cursor = 32;
    lcd_refresh(&display);
    uint32_t blink = milliseconds();
#else
    static UI ui;
    uart_flash(PSTR("NeuroCPU-8 READY\n"));
    ui_display(&ui,&display);
    lcd_refresh(&display);
#endif
    for (;;) {
        uint32_t now = milliseconds();
        if (now - last_scan < 5u) continue;
        last_scan = now;
        uint8_t key = keys_sample(&keys,matrix(),now);
#ifdef DIAGNOSTIC
        if (now - blink >= 500u) {
            blink += 500u;
            PINB = _BV(PINB5);
        }
        if (key) {
            display.cells[26] = (char)key;
            uart(key);
            uart('\n');
            lcd_refresh(&display);
        }
#else
        if (key) ui_key(&ui,key,now);
        else ui_tick(&ui,now);
        ui_display(&ui,&display);
        lcd_refresh(&display);
#endif
    }
}
