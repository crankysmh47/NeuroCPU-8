#include "cpu.h"

#ifdef __AVR__
_Static_assert(offsetof(Program,length) == 96, "AVR program layout");
_Static_assert(offsetof(VM,acc) == 0 && offsetof(VM,slots) == 2 &&
               offsetof(VM,pc) == 6 && offsetof(VM,input_slot) == 7 &&
               offsetof(VM,output) == 8, "AVR register layout");
#endif

int16_t literal(const uint8_t *instruction)
{
    uint16_t bits = instruction[1] | (uint16_t)instruction[2] << 8;
    return (int16_t)(bits <= 32767u ? (int32_t)bits : (int32_t)bits - 65536);
}

bool verify(const Program *p)
{
    if (!p->length || p->length > sizeof p->bytes || p->length % 3) return false;
    uint8_t slots = 0;
    bool acc = false, output = false;
    for (uint8_t pc = 0; pc < p->length; pc += 3) {
        const uint8_t *instruction = p->bytes + pc;
        uint8_t op = instruction[0], slot = instruction[1], hi = instruction[2];
        if (op == HALT) return !slot && !hi && output && pc + 3 == p->length;
        if (op == OUT) {
            if (slot || hi || !acc) return false;
            output = true;
        } else if (op == IN || op == STORE) {
            if (slot > 1 || hi || (op == STORE && !acc)) return false;
            slots |= 1u << slot;
        } else {
            if (op >= LOAD + SLOT && op <= MOD + SLOT) {
                if (slot > 1 || hi || !(slots & (1u << slot))) return false;
                op -= SLOT;
            }
            if (op < LOAD || op > MOD || (!acc && op != LOAD)) return false;
            acc = true;
        }
    }
    return false;
}
