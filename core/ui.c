#include "cpu.h"
#include <string.h>

#ifdef __AVR__
#define READ(p) pgm_read_byte(p)
#define MESSAGE(s) PSTR(s)
#else
#define READ(p) (*(p))
#define MESSAGE(s) (s)
#endif

static const char cycles[10][6] FLASH = {
    "0", "1-", "abc2", "def3", "ghi4", "jkl5", "mno6", "pqrs7", "tuv8", "wxyz9"
};

char *format_number(char *buffer, int16_t value)
{
    char *end = buffer + 6;
    uint16_t magnitude = value < 0 ? (uint16_t)(-(int32_t)value) : (uint16_t)value;
    *end = 0;
    do {
        *--end = (char)('0' + magnitude % 10u);
        magnitude /= 10u;
    } while (magnitude);
    if (value < 0) *--end = '-';
    return end;
}

static void clear(UI *ui)
{
    ui->length = ui->pending = 0;
    ui->line[0] = 0;
}

static void append(UI *ui, char c)
{
    ui->line[ui->length++] = c;
    ui->line[ui->length] = 0;
}

static void commit(UI *ui)
{
    if (!ui->pending) return;
    append(ui, (char)READ(&cycles[ui->pending - '0'][ui->cycle]));
    ui->pending = 0;
}

void ui_tick(UI *ui, uint32_t now)
{
    if (ui->pending && now - ui->tapped >= 750u) commit(ui);
}

static void execute(UI *ui, const Program *program)
{
    Status status = vm_run(&ui->vm, program);
    if (status == WAIT) {
        ui->screen = PROMPT;
        clear(ui);
    } else {
        ui->screen = status == DONE ? RESULT : ERROR;
        ui->error = status;
        log_result(status,ui->vm.output);
    }
}

static void fail(UI *ui, Status status, bool prompt)
{
    ui->screen = prompt ? PROMPT_ERROR : ERROR;
    ui->error = status;
    log_result(status,0);
}

void ui_key(UI *ui, uint8_t key, uint32_t now)
{
    ui_tick(ui,now);
    bool prompt = ui->screen == PROMPT || ui->screen == PROMPT_ERROR;
    bool digit = key >= '0' && key <= '9';
    if (key == 'D') {
        if (prompt) {
            clear(ui);
            ui->screen = EDIT;
        } else if (ui->screen != EDIT || (!ui->length && !ui->pending)) {
            if (!ui->saved.length) return;
            ui->vm = (VM){0};
            clear(ui);
            log_program(&ui->saved);
            execute(ui,&ui->saved);
        }
        return;
    }
    if (key == 'C') {
        clear(ui);
        ui->screen = prompt ? PROMPT : EDIT;
        return;
    }
    if (ui->screen == RESULT) {
        if (!digit && key != '*') return;
        clear(ui);
        ui->screen = EDIT;
    }
    if (ui->screen == ERROR || ui->screen == PROMPT_ERROR) {
        if (key != 'A' && !digit && key != '*') return;
        if (!prompt && key != 'A' && ui->error != FULL) clear(ui);
        ui->screen = prompt ? PROMPT : EDIT;
    }
    if (key == 'A') {
        if (ui->pending) ui->pending = 0;
        else if (ui->length) ui->line[--ui->length] = 0;
    } else if (digit && key == ui->pending) {
        ++ui->cycle;
        if (!READ(&cycles[key - '0'][ui->cycle])) ui->cycle = 0;
        ui->tapped = now;
    } else {
        commit(ui);
        if (digit || key == '*') {
            if (ui->length == 95) fail(ui,FULL,prompt);
            else if (digit) {
                ui->pending = key;
                ui->cycle = 0;
                ui->tapped = now;
            } else append(ui,' ');
        } else if (key == '#') {
            if (prompt) {
                int16_t value;
                Status status = decimal(ui->line,ui->length,&value);
                if (status) fail(ui,status,true);
                else {
                    ui->vm.slots[ui->vm.input_slot] = value;
                    execute(ui,&ui->saved);
                }
            } else {
                bool reusable;
                Status status = compile(ui->line,&ui->scratch,&reusable,&ui->inference_count);
                if (status) fail(ui,status,false);
                else {
                    if (reusable) ui->saved = ui->scratch;
                    ui->vm = (VM){0};
                    log_program(&ui->scratch);
                    execute(ui,&ui->scratch);
                }
            }
        }
    }
}

static void write_message(char *target, const char *message)
{
    for (uint8_t i = 0; i < 16; ++i) {
        char c = (char)READ(message + i);
        if (!c) break;
        target[i] = c;
    }
}

static const char *error_text(Status status)
{
    switch (status) {
    case UNSET: return MESSAGE("UNSET VARIABLE");
    case ZERO: return MESSAGE("DIV BY ZERO");
    case OVERFLOW: return MESSAGE("OVERFLOW");
    case FULL: return MESSAGE("FULL");
    case VALUE: return MESSAGE("INVALID VALUE");
    case BAD_CODE: return MESSAGE("BAD BYTECODE");
    default: return MESSAGE("SYNTAX ERROR");
    }
}

void ui_display(const UI *ui, Display *display)
{
    memset(display->cells,' ',32);
    display->cursor = 32;
    if (ui->screen == ERROR || ui->screen == PROMPT_ERROR) {
        write_message(display->cells,MESSAGE("ERROR"));
        write_message(display->cells + 16,error_text(ui->error));
        return;
    }
    if (ui->screen == RESULT) {
        char buffer[7];
        const char *number = format_number(buffer,ui->vm.output);
        write_message(display->cells,MESSAGE("RESULT"));
        memcpy(display->cells + 16,number,strlen(number));
        return;
    }
    uint8_t width = 32, offset = 0;
    if (ui->screen == PROMPT) {
        write_message(display->cells,ui->vm.input_slot ? MESSAGE("ENTER B") : MESSAGE("ENTER A"));
        width = offset = 16;
    }
    uint8_t total = ui->length + !!ui->pending;
    uint8_t start = total > width ? total - width : 0;
    memcpy(display->cells + offset,ui->line + start,ui->length - start);
    if (ui->pending)
        display->cells[offset + ui->length - start] = (char)READ(&cycles[ui->pending - '0'][ui->cycle]);
    uint8_t end = total - start;
    display->cursor = offset + (end == width || ui->pending ? end - 1 : end);
}

uint8_t keys_sample(Keys *keys, uint8_t raw, uint32_t now)
{
    if (now - keys->scanned < 5u) return 0;
    keys->scanned = now;
    if (raw == 255) keys->locked = true;
    if (raw != keys->candidate) {
        keys->candidate = raw;
        keys->since = now;
    }
    if (now - keys->since < 20u) return 0;
    if (keys->locked) {
        if (!raw) {
            keys->locked = false;
            keys->stable = 0;
        }
        return 0;
    }
    if (raw == keys->stable) return 0;
    if (keys->stable && raw) {
        keys->locked = true;
        return 0;
    }
    keys->stable = raw;
    return raw;
}
