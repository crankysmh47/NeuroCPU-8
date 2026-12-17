/* Drives the actual firmware through the simulated keypad pins. */
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include "sim_avr.h"
#include "sim_elf.h"
#include "avr_ioport.h"
#include "avr_uart.h"

static avr_t *avr;
static avr_irq_t *columns[4];
static int key = -1;
static unsigned selected, min_sp = 0x900;
static char serial[4096], lcd[2][17];
static size_t length;
static unsigned last, address, upper, four_bit, low;
static uint32_t infer_pc = UINT32_MAX;
static unsigned infer_sp;
static uint64_t infer_start, submit, display_time;
static char target[2][17];

static void matrix(void)
{
    for (unsigned c = 0; c < 4; ++c)
        avr_raise_irq(columns[c], !(key >= 0 && c == (unsigned)key % 4 &&
                                    (selected & (1u << (key / 4)))));
}

static void rows(avr_irq_t *irq, uint32_t value, void *unused)
{
    (void)irq; (void)unused;
    selected = value & 15;
    matrix();
}

static void uart(avr_irq_t *irq, uint32_t value, void *unused)
{
    (void)irq; (void)unused;
    if (value == '\r') return;
    assert(length + 1 < sizeof serial);
    serial[length++] = (char)value;
}

static void lcd_port(avr_irq_t *irq, uint32_t value, void *unused)
{
    (void)irq; (void)unused;
    if ((last & 128) && !(value & 128)) {
        unsigned nibble = (value >> 2) & 15;
        if (!four_bit) four_bit = nibble == 2;
        else if (!low) { upper = nibble << 4; low = 1; }
        else {
            unsigned byte = upper | nibble;
            low = 0;
            if (value & 64) {
                if ((address & 63) < 16) lcd[address >= 64][address & 63] = (char)byte;
                ++address;
            } else if (byte & 128) address = byte & 127;
            else if (byte == 1) {
                memset(lcd[0],' ',16);
                memset(lcd[1],' ',16);
                address = 0;
            }
        }
    }
    if (submit && !display_time && !strcmp(lcd[0],target[0]) && !strcmp(lcd[1],target[1]))
        display_time = avr->cycle - submit;
    last = value;
}

static void advance(unsigned ms)
{
    avr_cycle_count_t until = avr->cycle + 16000u * ms;
    while (avr->cycle < until) {
        int state = avr_run(avr);
        assert(state != cpu_Crashed && state != cpu_Done);
        unsigned sp = avr->data[0x5d] | (unsigned)avr->data[0x5e] << 8;
        if (sp >= 0x100 && sp < min_sp) min_sp = sp;
        if (!infer_start && avr->pc == infer_pc) {
            infer_start = avr->cycle;
            infer_sp = sp;
        } else if (infer_start && sp == infer_sp+2) {
            printf("Inference cycles %llu\n",(unsigned long long)(avr->cycle-infer_start));
            infer_start = 0;
        }
    }
}

static void press(char c)
{
    const char *layout = "123A456B789C*0#D";
    const char *p = strchr(layout,c);
    assert(p);
    if (c == '#' && target[0][0]) {
        submit = avr->cycle;
        display_time = 0;
    }
    key = p - layout;
    matrix();
    advance(30);
    key = -1;
    matrix();
    advance(30);
}

static void enter(const char *text)
{
    const char *const cycles[] = {"0","1-","abc2","def3","ghi4","jkl5","mno6","pqrs7","tuv8","wxyz9"};
    for (; *text; ++text) {
        if (*text == ' ') { press('*'); continue; }
        unsigned digit = 0;
        const char *p = NULL;
        while (digit < 10 && !(p = strchr(cycles[digit],*text))) ++digit;
        assert(p);
        for (size_t i = 0; i <= (size_t)(p - cycles[digit]); ++i) press('0' + digit);
        press('B');
    }
    press('#');
    advance(400);
}

static void measure(const char *first,const char *second)
{
    snprintf(target[0],17,"%-16s",first);
    snprintf(target[1],17,"%-16s",second);
}

static void expect(const char *first, const char *second)
{
    char a[17], b[17];
    snprintf(a,17,"%-16s",first);
    snprintf(b,17,"%-16s",second);
    if (strcmp(lcd[0],a) || strcmp(lcd[1],b))
        fprintf(stderr,"LCD [%s] [%s], expected [%s] [%s]\n",lcd[0],lcd[1],a,b);
    assert(!strcmp(lcd[0],a) && !strcmp(lcd[1],b));
    if (target[0][0]) {
        assert(display_time);
        printf("Submit-to-LCD cycles %llu\n",(unsigned long long)display_time);
        target[0][0] = 0;
        submit = 0;
    }
}

int main(int argc, char **argv)
{
    assert(argc == 3);
    elf_firmware_t image = {0};
    assert(!elf_read_firmware(argv[1],&image));
    avr = avr_make_mcu_by_name("atmega328p");
    assert(avr && !avr_init(avr));
    avr->frequency = 16000000;
    avr_load_firmware(avr,&image);
    bool language = !strcmp(argv[2],"language");
    if (!strcmp(argv[2],"final") || language)
        for (uint32_t i=0;i<image.symbolcount;i++)
            if (!strcmp(image.symbol[i]->symbol,language ? "infer_ids" : "infer"))
                infer_pc=image.symbol[i]->addr;
    uint32_t uart_flags = 0;
    avr_ioctl(avr,AVR_IOCTL_UART_SET_FLAGS('0'),&uart_flags);
    avr_irq_register_notify(avr_io_getirq(avr,AVR_IOCTL_UART_GETIRQ('0'),UART_IRQ_OUTPUT),uart,NULL);
    avr_irq_register_notify(avr_io_getirq(avr,AVR_IOCTL_IOPORT_GETIRQ('D'),IOPORT_IRQ_REG_PORT),lcd_port,NULL);
    for (unsigned c = 0; c < 4; ++c)
        columns[c] = avr_io_getirq(avr,AVR_IOCTL_IOPORT_GETIRQ('C'),c);
    avr_irq_register_notify(avr_io_getirq(avr,AVR_IOCTL_IOPORT_GETIRQ('B'),IOPORT_IRQ_DIRECTION_ALL),rows,NULL);
    matrix();
    advance(200);
    if (!strcmp(argv[2],"diagnostic")) {
        for (unsigned i=0; i<250 && !strstr(serial,"SELF TEST PASS\n") && !strstr(serial,"SELF TEST FAIL\n"); ++i) advance(100);
        if (!strstr(serial,"SELF TEST PASS\n")) fprintf(stderr,"Diagnostic serial: %s\n",serial);
        assert(strstr(serial,"SELF TEST PASS\n"));
        advance(10);
        expect("NEUROCPU-8 DIAG","PASS KEY:");
        for (const char *p = "123A456B789C*0#D"; *p; ++p) {
            press(*p);
            char line[] = "PASS KEY: X";
            line[10] = *p;
            expect("NEUROCPU-8 DIAG",line);
        }
        avr_ioport_state_t a,b;
        avr_ioctl(avr,AVR_IOCTL_IOPORT_GETSTATE('B'),&a);
        advance(500);
        avr_ioctl(avr,AVR_IOCTL_IOPORT_GETSTATE('B'),&b);
        assert((a.port ^ b.port) & 32);
    } else if (!strcmp(argv[2],"final") || language) {
        for (const char *p = "23B3*12222*2663*5555"; *p; ++p) press(*p);
        expect("add 12 and 5","");
        measure("RESULT","17");
        press('#'); advance(150); expect("RESULT","17");
        assert(strstr(serial,"10 0C 00\n11 05 00\n30 00 00\n00 00 00\nRESULT 17\n"));
        measure("ENTER A","");
        enter("make a program that adds two numbers and doubles the result");
        expect("ENTER A","");
        enter("7"); expect("ENTER B","");
        enter("5"); expect("RESULT","24");
        enter("make a program that adds two numbers then bad");
        expect("ERROR","SYNTAX ERROR");
        press('D'); advance(150); expect("ENTER A","");
        enter("2"); expect("ENTER B","");
        enter("9"); expect("RESULT","22");
        measure("ERROR","DIV BY ZERO");
        enter("divide 12 by 0"); expect("ERROR","DIV BY ZERO");
        char long_line[96];
        memset(long_line,' ',95);
        long_line[95]=0;
        const char *chain="set a to 7 then set b to 5 then subtract b from a then multiply by 3 then add 2";
        memcpy(long_line,chain,strlen(chain));
        measure("RESULT","8");
        enter(long_line); expect("RESULT","8");
        assert(strstr(serial,"ERROR 04\n"));
        if (language) {
            const char *const commands[]={
                "increase 12 by 5","remove 5 from 12","find the product of 7 and 8",
                "divide 3 into 12","double 12","triple 12","halve 12",
                "increase 12 by 5 then triple the result",
                "take 3 away from 10 then multiply the answer by 4",
                "add 12 and 5 then triple the result",
                "please increase 12 by 5",
                "subtract 7 from 9 then halve the result",
                "5 plus 7 then triple the result",
                "19 reduced by 6",
                "set a to 4 then increase a by 3 then triple it",
                "halve 18 and add 1 then triple the answer"
            };
            const char *const answers[]={"17","7","56","4","24","36","6","51","28","51","17","1","36","13","21","30"};
            for (unsigned i=0;i<sizeof commands/sizeof commands[0];i++) {
                measure("RESULT",answers[i]);
                enter(commands[i]);
                expect("RESULT",answers[i]);
            }
            measure("ENTER A","");
            enter("make a program that finds the sum of two numbers");expect("ENTER A","");
            enter("7");expect("ENTER B","");
            enter("5");expect("RESULT","12");
            enter("find the maximum after adding 1 and 2");expect("ERROR","SYNTAX ERROR");
            press('D');advance(200);expect("ENTER A","");
            enter("2");expect("ENTER B","");
            enter("9");expect("RESULT","11");
            enter("create a program that divides the second number by the first then triple it");
            expect("ENTER A","");
            enter("3");expect("ENTER B","");
            enter("12");expect("RESULT","12");
            press('D');advance(200);expect("ENTER A","");
            enter("4");enter("20");expect("RESULT","15");
        }
        four_bit = low = last = 0;
        avr_reset(avr);
        advance(200);
        press('D');
        expect("","");
    } else {
        for (unsigned i=0; i<120 && !strstr(serial,"AVR CASES PASS\n") && !strstr(serial,"AVR CASES FAIL\n"); ++i) advance(100);
        if (!strstr(serial,"AVR CASES PASS\n")) fprintf(stderr,"Acceptance serial: %s\n",serial);
        assert(strstr(serial,"AVR CASES PASS\n"));
    }
    printf("%s simulation passed; lowest observed SP = 0x%03X\n",argv[2],min_sp);
    avr_terminate(avr);
    return 0;
}
