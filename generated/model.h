#pragma once
#include <stdint.h>
#ifdef __AVR__
#include <avr/pgmspace.h>
#define FLASH PROGMEM
#else
#define FLASH
#endif
enum { T_PAD, T_ADD, T_AND, T_BY, T_DIVIDE, T_DOUBLE, T_FROM, T_MINUS, T_MOD, T_MULTIPLY, T_N, T_NUMBERS, T_OVER, T_PLUS, T_RESULT, T_SUBTRACT, T_THE, T_TIMES, T_TWO };
enum { C_ADD, C_SUB, C_RSUB, C_MUL, C_DIV, C_MOD, C_DOUBLE };
#include "model_dims.h"
extern const int8_t weights_in[4 * VOCAB][HIDDEN] FLASH;
extern const int8_t weights_out[CLASSES][HIDDEN] FLASH;
extern const char vocabulary[VOCAB][9] FLASH;
void infer(const uint8_t tokens[4], int32_t scores[CLASSES]);
