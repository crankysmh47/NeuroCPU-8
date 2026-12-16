#pragma once
#include "model.h"
#include <stdbool.h>
#include <stddef.h>

#include "opcodes.h"
typedef uint8_t Status;
enum { SYNTAX = 1, UNSET = 2, FULL = 8, VALUE = 9 };

typedef struct {
    uint8_t bytes[96], length;
} Program;
typedef struct {
    int16_t acc, slots[2];
    uint8_t pc, input_slot;
    int16_t output;
} VM;
typedef struct {
    uint32_t inference_count;
    Program scratch, saved;
    VM vm;
    char line[96];
    uint32_t tapped;
    uint8_t length, cycle, pending, screen, error;
} UI;
typedef struct {
    uint32_t since, scanned;
    uint8_t candidate, stable;
    bool locked;
} Keys;
enum { EDIT, RESULT, ERROR, PROMPT, PROMPT_ERROR };
typedef struct {
    char cells[32];
    uint8_t cursor;
} Display;

Status decimal(const char *text, size_t length, int16_t *value);
Status compile(const char *line, Program *program, bool *reusable, uint32_t *calls);
bool verify(const Program *program);
int16_t literal(const uint8_t *instruction);
Status arithmetic(uint8_t op, int16_t left, int16_t right, int16_t *result);
Status vm_run(VM *vm, const Program *program);
void ui_key(UI *ui, uint8_t key, uint32_t now);
void ui_tick(UI *ui, uint32_t now);
void ui_display(const UI *ui, Display *display);
uint8_t keys_sample(Keys *keys, uint8_t raw, uint32_t now);
void log_program(const Program *program);
void log_result(Status status, int16_t value);
char *format_number(char *buffer, int16_t value);
