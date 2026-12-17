#include "cpu.h"

#ifndef NEURO_V3
void infer(const uint8_t tokens[4], int32_t scores[CLASSES])
{
    int16_t hidden[HIDDEN] = {0};
    for (uint8_t position = 0; position < 4; ++position) {
        if (!tokens[position]) continue;
        const int8_t *row = weights_in[position * VOCAB + tokens[position]];
        for (uint8_t j = 0; j < HIDDEN; ++j) hidden[j] += row[j];
    }
    for (uint8_t i = 0; i < CLASSES; ++i) {
        scores[i] = 0;
        for (uint8_t j = 0; j < HIDDEN; ++j)
            if (hidden[j] > 0) scores[i] += (int32_t)hidden[j] * weights_out[i][j];
    }
}

#endif

Status arithmetic(uint8_t op, int16_t left, int16_t right, int16_t *result)
{
    int32_t value;
    switch (op) {
    case LOAD: value = right; break;
    case ADD: value = (int32_t)left + right; break;
    case SUB: value = (int32_t)left - right; break;
    case MUL: value = (int32_t)left * right; break;
    case DIV:
    case MOD:
        if (!right) return ZERO;
        if (left == INT16_MIN && right == -1) return OVERFLOW;
        value = op == DIV ? left / right : left % right;
        break;
    default: return BAD_CODE;
    }
    if (value < INT16_MIN || value > INT16_MAX) return OVERFLOW;
    *result = (int16_t)value;
    return OK;
}

Status vm_run(VM *vm, const Program *p)
{
    while (vm->pc <= 93 && vm->pc + 3 <= p->length) {
        const uint8_t *instruction = p->bytes + vm->pc;
        uint8_t op = instruction[0], slot = instruction[1];
        vm->pc += 3;
        if (op == HALT) return DONE;
        if (op == OUT) {
            vm->output = vm->acc;
            continue;
        }
        if (op == IN || op == STORE) {
            if (slot > 1 || instruction[2]) return BAD_CODE;
            if (op == IN) {
                vm->input_slot = slot;
                return WAIT;
            }
            vm->slots[slot] = vm->acc;
            continue;
        }
        int16_t value = literal(instruction);
        if (op >= LOAD + SLOT && op <= MOD + SLOT) {
            if (slot > 1 || instruction[2]) return BAD_CODE;
            value = vm->slots[slot];
            op -= SLOT;
        }
        Status status = arithmetic(op, vm->acc, value, &vm->acc);
        if (status) return status;
    }
    return BAD_CODE;
}
